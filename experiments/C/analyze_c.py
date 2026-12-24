"""Aggregate and plot the C robustness experiments.

Run from the FiveLens root:
    python experiments/C/analyze_c.py
Inputs:
    runs/c7_control/{features.pt,robust.pt,manifest.json}
    runs/c20_control/{features.pt,robust.pt,shift.csv,manifest.json}
Outputs are written next to this script.
"""
from pathlib import Path
import csv
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lab.core import CN  # noqa: E402
from lab.metrics import paired  # noqa: E402

HERE = Path(__file__).resolve().parent
EPS = [1, 2, 4, 8]
MODELS = ["KD", "CleanFT", "AT"]
COLORS = {"KD": "#7F7F7F", "CleanFT": "#C9A227", "AT": "#445437"}
FONT = Path("C:/Windows/Fonts/msyh.ttc")
if FONT.exists():
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False


def load_robust(run, steps):
    robust = torch.load(run / "robust.pt", map_location="cpu", weights_only=True)
    data = torch.load(run / "features.pt", map_location="cpu", weights_only=True)
    test = data["split"]["test"]
    y = data["y"][test]
    rows = data["rows"][test]
    metrics = []
    for model in MODELS:
        rec = robust[model]
        clean_pred = rec["logits"][test].argmax(1)
        clean_ok = clean_pred == y
        clean_acc = clean_ok.float().mean().item()
        metrics.append(dict(stage="C", pgd_steps=steps, model=model, attack="clean", eps=0,
                            acc=clean_acc, correct=int(clean_ok.sum()), total=len(y),
                            both=clean_acc, drop=0.0, linf=0.0))
        for eps in EPS:
            for attack in ["FGSM", "PGD"]:
                key = f"{attack}{eps}"
                rec_attack = rec["attacks"][key]
                pred = rec_attack["logits"].argmax(1)
                ok = pred == y
                acc = ok.float().mean().item()
                metrics.append(dict(
                    stage="C", pgd_steps=steps, model=model, attack=attack, eps=eps,
                    acc=acc, correct=int(ok.sum()), total=len(y),
                    both=(clean_ok & ok).float().mean().item(),
                    drop=(clean_ok & ~ok).sum().item() / max(1, int(clean_ok.sum())),
                    linf=rec_attack["max_delta"],
                ))
    return robust, data, metrics, rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def chosen_epoch(history, mode):
    if mode == "AT":
        return max(history, key=lambda row: row[1] + row[2])[0]
    return max(history, key=lambda row: row[1])[0]


def main():
    robust7, data, metrics7, rows = load_robust(ROOT / "runs" / "c7_control", 7)
    robust20, _, metrics20, _ = load_robust(ROOT / "runs" / "c20_control", 20)
    all_metrics = metrics7 + metrics20
    write_csv(HERE / "metrics.csv", all_metrics)

    # direct comparison at the same epsilon (accuracy difference: 7-step minus 20-step)
    compare = []
    for model in MODELS:
        for attack in ["FGSM", "PGD"]:
            for eps in EPS:
                a = next(x for x in metrics7 if x["model"] == model and x["attack"] == attack and x["eps"] == eps)
                b = next(x for x in metrics20 if x["model"] == model and x["attack"] == attack and x["eps"] == eps)
                compare.append(dict(model=model, attack=attack, eps=eps, acc7=a["acc"], acc20=b["acc"],
                                    diff7_minus_20=a["acc"] - b["acc"]))
    write_csv(HERE / "steps_compare.csv", compare)

    # clean-control-focused table: clean and eps=4/255
    control = []
    for model in MODELS:
        clean = next(x for x in metrics20 if x["model"] == model and x["attack"] == "clean")
        fgsm = next(x for x in metrics20 if x["model"] == model and x["attack"] == "FGSM" and x["eps"] == 4)
        pgd = next(x for x in metrics20 if x["model"] == model and x["attack"] == "PGD" and x["eps"] == 4)
        pgd7 = next(x for x in metrics7 if x["model"] == model and x["attack"] == "PGD" and x["eps"] == 4)
        control.append(dict(model=model, clean=clean["acc"], fgsm4=fgsm["acc"], pgd7_4=pgd7["acc"], pgd20_4=pgd["acc"]))
    write_csv(HERE / "control_compare.csv", control)

    # class-wise PGD-4 accuracy, useful for the failure case discussion
    per_class = []
    robust = robust20
    y = data["y"][data["split"]["test"]]
    for model in MODELS:
        rec = robust[model]
        clean_pred = rec["logits"][data["split"]["test"]].argmax(1)
        adv_pred = rec["attacks"]["PGD4"]["logits"].argmax(1)
        for c in range(6):
            mask = y == c
            per_class.append(dict(model=model, label=CN[c], clean=(clean_pred[mask] == c).float().mean().item(),
                                  pgd4=(adv_pred[mask] == c).float().mean().item()))
    write_csv(HERE / "per_class.csv", per_class)

    # natural degradation
    natural = []
    with (ROOT / "runs" / "c20_control" / "shift.csv").open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if row["model"] in MODELS:
                natural.append(dict(model=row["model"], condition=row["condition"],
                                    accuracy=float(row["accuracy"]), prediction_changed=float(row["prediction_changed"]),
                                    id_reject=float(row["id_reject"]), accepted_wrong=float(row["accepted_wrong"])))
    write_csv(HERE / "natural.csv", natural)

    # a concrete failure case: AT clean-correct, PGD-4 wrong
    test = data["split"]["test"]
    ids = test
    rec = robust20["AT"]
    clean_pred = rec["logits"][ids].argmax(1)
    adv_pred = rec["attacks"]["PGD4"]["logits"].argmax(1)
    ok = (clean_pred == y) & (adv_pred != y)
    conf = rec["logits"][ids].softmax(1).max(1).values
    candidates = torch.where(ok)[0]
    failure_rows = []
    for i in candidates:
        failure_rows.append(dict(
            cifar_test_id=int(rows[i] - 50000), internal_row=int(rows[i]),
            truth=CN[int(y[i])], clean_pred=CN[int(clean_pred[i])], pgd4_pred=CN[int(adv_pred[i])],
            clean_confidence=float(conf[i]),
        ))
    failure_rows = sorted(failure_rows, key=lambda x: -x["clean_confidence"])
    write_csv(HERE / "failure_cases.csv", failure_rows[:20])
    failure = failure_rows[0] if failure_rows else None

    # summary JSON
    def acc_at(metrics, model, attack, eps):
        return next(x["acc"] for x in metrics if x["model"] == model and x["attack"] == attack and x["eps"] == eps)

    def logits_at(model, attack, eps):
        if attack == "clean":
            return robust20[model]["logits"][test]
        return robust20[model]["attacks"][f"{attack}{eps}"]["logits"]

    paired_diffs = {}
    for attack, eps in [("clean", 0), ("FGSM", 4), ("PGD", 4), ("PGD", 8)]:
        key = "clean" if attack == "clean" else f"{attack}{eps}"
        paired_diffs[key] = {
            "AT_vs_KD": paired(logits_at("AT", attack, eps), logits_at("KD", attack, eps), y),
            "CleanFT_vs_KD": paired(logits_at("CleanFT", attack, eps), logits_at("KD", attack, eps), y),
        }

    summary = {
        "run": "FiveLens / group C robustness",
        "data": {"known_test": len(y), "classes": 6, "seed": 42, "pgd_steps": [7, 20], "eps_255": EPS},
        "clean": {m: acc_at(metrics20, m, "clean", 0) for m in MODELS},
        "pgd20": {m: {str(e): acc_at(metrics20, m, "PGD", e) for e in EPS} for m in MODELS},
        "fgsm20": {m: {str(e): acc_at(metrics20, m, "FGSM", e) for e in EPS} for m in MODELS},
        "pgd7": {m: {str(e): acc_at(metrics7, m, "PGD", e) for e in EPS} for m in MODELS},
        "chosen_epoch": {"AT": chosen_epoch(robust20["history"], "AT"),
                         "CleanFT": chosen_epoch(robust20["clean_history"], "CleanFT")},
        "max_linf": max(x["linf"] for x in all_metrics),
        "failure_case": failure,
        "per_class_pgd4": per_class,
        "natural": natural,
        "paired_diffs_pp": paired_diffs,
        "reproduce": {
            "unit_tests": "python -m unittest discover -s tests -v",
            "c7": "python fork.py C runs/c7_control pgd=7 \"eps=[1,2,4,8]\" clean_control=true && python run.py C --out runs/c7_control --config runs/c7_control/config.json",
            "c20": "python fork.py C runs/c20_control pgd=20 \"eps=[1,2,4,8]\" clean_control=true && python run.py C --out runs/c20_control --config runs/c20_control/config.json",
            "shift": "python shift.py --out runs/c20_control --students-only",
        },
    }
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- figures ----
    plt.rcParams.update({"figure.dpi": 180, "savefig.dpi": 180, "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6), sharey=True)
    for ax, attack, title in [(axes[0], "PGD", "PGD-20"), (axes[1], "FGSM", "FGSM")]:
        for model in MODELS:
            vals = [next(x["acc"] for x in metrics20 if x["model"] == model and x["attack"] == attack and x["eps"] == e) for e in EPS]
            ax.plot(EPS, [v * 100 for v in vals], marker="o", label=model, color=COLORS[model], linewidth=1.8)
        ax.set_title(title)
        ax.set_xlabel("扰动预算 ε (/255)")
        ax.set_xticks(EPS)
        ax.grid(alpha=0.25)
        ax.set_ylim(0, 75)
    axes[0].set_ylabel("测试准确率 (%)")
    axes[1].legend(frameon=False)
    fig.suptitle("扰动预算对鲁棒准确率的影响（干净对照与 AT）", fontsize=12)
    fig.tight_layout()
    fig.savefig(HERE / "fig_robustness_curves.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.3))
    axes[0].bar(MODELS, [acc_at(metrics20, m, "clean", 0) * 100 for m in MODELS],
                color=[COLORS[m] for m in MODELS], width=0.58)
    axes[0].set_ylim(0, 80)
    axes[0].set_ylabel("测试准确率 (%)")
    axes[0].set_title("干净测试准确率")
    axes[0].grid(axis="y", alpha=0.2)
    axes[1].bar(MODELS, [acc_at(metrics20, m, "PGD", 4) * 100 for m in MODELS],
                color=[COLORS[m] for m in MODELS], width=0.58)
    axes[1].set_ylim(0, 80)
    axes[1].set_ylabel("测试准确率 (%)")
    axes[1].set_title("PGD-20，ε = 4/255")
    axes[1].grid(axis="y", alpha=0.2)
    fig.suptitle("同轮数干净对照：额外训练轮数本身不带来鲁棒性", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(HERE / "fig_clean_control.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 3.5))
    conditions = ["clean", "gray", "blur", "dim"]
    labels = ["干净", "灰度", "模糊", "变暗"]
    width = 0.24
    for k, model in enumerate(MODELS):
        vals = [next(x["accuracy"] for x in natural if x["model"] == model and x["condition"] == c) * 100 for c in conditions]
        ax.bar([i + (k - 1) * width for i in range(len(conditions))], vals, width=width,
               label=model, color=COLORS[model])
    ax.set_xticks(range(len(conditions)), labels)
    ax.set_ylim(0, 80)
    ax.set_ylabel("测试准确率 (%)")
    ax.set_title("自然退化：对抗微调不等于光照/模糊鲁棒")
    ax.legend(frameon=False, ncol=3)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(HERE / "fig_natural.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    for model in ["CleanFT", "AT"]:
        hist = robust20["clean_history"] if model == "CleanFT" else robust20["history"]
        ax.plot([r[0] for r in hist], [r[1] * 100 for r in hist], marker="o", linestyle="--",
                label=f"{model} clean", color=COLORS[model], alpha=0.65)
        ax.plot([r[0] for r in hist], [r[2] * 100 for r in hist], marker="o",
                label=f"{model} val-FGSM", color=COLORS[model])
    ax.set_xlabel("robust epoch")
    ax.set_ylabel("验证准确率 (%)")
    ax.set_title("验证曲线：AT 与 CleanFT（4 轮）")
    ax.legend(frameon=False, ncol=2, fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(HERE / "fig_training.png", bbox_inches="tight")
    plt.close(fig)

    # compact markdown table for copying into the course report
    lines = ["| 模型 | 干净 | FGSM 4 | PGD-7 4 | PGD-20 4 |", "|---|---:|---:|---:|---:|"]
    for m in MODELS:
        row = next(x for x in control if x["model"] == m)
        lines.append(f"| {m} | {row['clean']*100:.2f}% | {row['fgsm4']*100:.2f}% | {row['pgd7_4']*100:.2f}% | {row['pgd20_4']*100:.2f}% |")
    (HERE / "table_eps4.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("Wrote", HERE)
    for m in MODELS:
        print(m, "clean", round(summary["clean"][m] * 100, 2),
              "PGD20@4", round(summary["pgd20"][m]["4"] * 100, 2),
              "PGD20@8", round(summary["pgd20"][m]["8"] * 100, 2))


if __name__ == "__main__":
    main()
