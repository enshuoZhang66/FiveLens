"""Aggregate Module B (student distillation) runs; write compact CSV/JSON/figures only.

Run from the repository root:
    python experiments/D/analyze_distill.py --runs runs
No model weights or datasets are copied into experiments/D/.
"""
import argparse
import csv
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from lab.core import NAMES, load  # noqa: E402
from lab.metrics import metrics, paired  # noqa: E402

ARMS = ["CE", "Hard", "KL", "KD"]
TEMPS = [1, 3, 5]
SPLITS = ["val", "test"]
OLIVE = "#4b6247"
GOLD = "#e8a317"
TEAL = "#2a8b83"
RED = "#bb5945"
GREY = "#708090"


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0])
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def font(size, bold=False):
    name = "arialbd.ttf" if bold else "arial.ttf"
    for p in [Path("C:/Windows/Fonts") / name, Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]:
        try:
            return ImageFont.truetype(str(p), size)
        except OSError:
            pass
    return ImageFont.load_default()


def line_chart(path, title, series, ylabel="Accuracy (%)"):
    """series = [(label, list of y, color)]; x = 1..len(y)."""
    w, h = 1600, 880
    L, R, T, B = 140, 65, 128, 118
    im = Image.new("RGB", (w, h), "#fcfcfa")
    d = ImageDraw.Draw(im)
    d.text((L, 38), title, fill="#20322f", font=font(39, True))
    vals = [v for _, ys, _ in series for v in ys]
    # Values are percentage points; pad and use 5-point ticks.
    lo, hi = min(vals) - 1.5, max(vals) + 1.5
    lo = max(0.0, math.floor(lo / 5) * 5)
    hi = math.ceil(hi / 5) * 5
    n = len(series[0][1])
    def xy(i, v):
        x = L + (w - R - L) * i / max(1, n - 1)
        y = T + (h - T - B) * (hi - v) / (hi - lo)
        return (round(x), round(y))
    tickn = int((hi - lo) / 5)
    for j in range(tickn + 1):
        v = lo + (hi - lo) * j / tickn
        y = xy(0, v)[1]
        d.line((L, y, w - R, y), fill="#d9ded9", width=2)
        d.text((L - 92, y - 16), f"{v:.1f}", fill="#394844", font=font(27))
    d.line((L, T, L, h - B), fill="#394844", width=3)
    d.line((L, h - B, w - R, h - B), fill="#394844", width=3)
    for i in range(n):
        if (i + 1) % 2 == 1 or i == n - 1:
            x = xy(i, lo)[0]
            d.text((x - 17, h - B + 20), str(i + 1), fill="#394844", font=font(25))
    d.text(((L + w - R) / 2 - 120, h - 51), "Training epoch", fill="#20322f", font=font(29, True))
    d.text((L - 115, 83), ylabel, fill="#20322f", font=font(25, True))
    for label, ys, color in series:
        pts = [xy(i, v) for i, v in enumerate(ys)]
        d.line(pts, fill=color, width=5, joint="curve")
        for i, (x, y) in enumerate(pts):
            r = 6
            d.ellipse((x - r, y - r, x + r, y + r), fill=color, outline="white", width=2)
    # legend in the unused upper-right area
    ly = h - B - 3 * 39 - 8
    maxw = max(d.textlength(label, font=font(25)) for label, _, _ in series)
    lx = w - R - int(maxw) - 78
    for label, ys, color in series:
        d.line((lx, ly + 15, lx + 38, ly + 15), fill=color, width=6)
        d.ellipse((lx + 14, ly + 10, lx + 24, ly + 20), fill=color)
        d.text((lx + 50, ly), label, fill="#20322f", font=font(25))
        ly += 39
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, optimize=True)


def grouped_bars(path, title, subtitle, labels, val, test, ymin=0.0, ymax=0.8):
    w, h = 1600, 900
    L, R, T, B = 140, 65, 155, 128
    im = Image.new("RGB", (w, h), "#fcfcfa")
    d = ImageDraw.Draw(im)
    d.text((L, 35), title, fill="#20322f", font=font(37, True))
    d.text((L, 88), subtitle, fill="#53645e", font=font(25))
    def yy(v):
        return round(T + (h - T - B) * (1 - (v - ymin) / (ymax - ymin)))
    for j in range(9):
        v = ymin + (ymax - ymin) * j / 8
        y = yy(v)
        d.line((L, y, w - R, y), fill="#d9ded9", width=2)
        d.text((L - 103, y - 15), f"{v:.2f}", fill="#394844", font=font(26))
    d.line((L, T, L, h - B), fill="#394844", width=3)
    d.line((L, h - B, w - R, h - B), fill="#394844", width=3)
    step = (w - L - R) / len(labels)
    bw = min(105, int(step * .25))
    for i, (lab, a, b) in enumerate(zip(labels, val, test)):
        cx = L + (i + .5) * step
        for off, v, col in [(-bw / 2 - 4, a, OLIVE), (bw / 2 + 4, b, GOLD)]:
            x0, x1 = round(cx + off - bw / 2), round(cx + off + bw / 2)
            y = yy(v)
            d.rectangle((x0, y, x1, yy(ymin)), fill=col)
            text = f"{100 * v:.2f}%"
            d.text((round(cx + off) - d.textlength(text, font=font(27, True)) / 2, y - 39),
                   text, fill="#20322f", font=font(27, True))
        d.multiline_text((cx, h - B + 20), lab, fill="#20322f", font=font(26, True), anchor="ma", align="center", spacing=6)
    # legend
    d.rounded_rectangle((w - R - 418, 45, w - R, 105), radius=10, fill="#ffffff", outline="#d7ddd7", width=2)
    d.rectangle((w - R - 396, 65, w - R - 364, 87), fill=OLIVE)
    d.text((w - R - 352, 61), "Validation", fill="#20322f", font=font(25))
    d.rectangle((w - R - 205, 65, w - R - 173, 87), fill=GOLD)
    d.text((w - R - 162, 61), "Test", fill="#20322f", font=font(25))
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    ap.add_argument("--registry", type=Path, default=HERE / "registry.json")
    a = ap.parse_args()
    reg = json.loads(a.registry.read_text(encoding="utf-8"))
    d = load(a.runs / "classroom" / "features.pt")
    y = d["y"]
    metric_rows, history_rows, logits = [], [], {}
    for e in reg:
        out = a.runs / e["run"]
        m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        c = m["config"]
        assert c["temperature"] == e["temperature"]
        cw = c.get("kd_cosine_weight", 3.0)
        rw = c.get("kd_relation_weight", 2.0)
        assert (cw, rw) == (e["kd_cosine_weight"], e["kd_relation_weight"])
        assert "B" in m["done"] and (out / "student.pt").exists()
        s = load(out / "student.pt")
        for arm in ARMS:
            logits[e["run"], arm] = s[arm]["logits"]
            row = {"variant": e["variant"], "run": e["run"], "temperature": e["temperature"],
                   "kd_cosine_weight": cw, "kd_relation_weight": rw, "geometry": e["geometry"], "arm": arm,
                   "selected_epoch": s[arm]["epoch"], "epochs": c["epochs"], "params": s[arm]["params"],
                   "train_seconds": round(s[arm]["seconds"], 3), "latency_ms": round(s[arm]["latency"], 6)}
            for split in SPLITS:
                ix = d["split"][split]
                mm = metrics(s[arm]["logits"][ix], y[ix])
                row.update({f"{split}_{k}": round(float(mm[k]), 8) for k in ("acc", "f1", "ece")})
                row[f"{split}_ci_low"], row[f"{split}_ci_high"] = map(lambda v: round(v, 8), mm["interval"])
                row[f"{split}_correct"] = int(round(mm["acc"] * len(ix)))
                row[f"{split}_n"] = len(ix)
            metric_rows.append(row)
            for ep, loss, val_acc in s[arm]["history"]:
                history_rows.append({"variant": e["variant"], "run": e["run"], "temperature": e["temperature"],
                                     "geometry": e["geometry"], "arm": arm, "epoch": ep,
                                     "loss": round(float(loss), 8), "val_acc": round(float(val_acc), 8)})
    write_csv(HERE / "metrics.csv", metric_rows)
    write_csv(HERE / "histories.csv", history_rows)
    idx = {(r["run"], r["arm"]): r for r in metric_rows}
    byvar = {e["variant"]: e for e in reg}
    geom_order = ["none", "cosine_only", "relation_only", "cosine+relation"]
    geo_rows = []
    for t in TEMPS:
        fullrun = byvar[f"t{t}_full"]["run"]
        for geom, run, arm in [("none", fullrun, "KL"), ("cosine_only", byvar[f"t{t}_cosine_only"]["run"], "KD"),
                                ("relation_only", byvar[f"t{t}_relation_only"]["run"], "KD"),
                                ("cosine+relation", fullrun, "KD")]:
            r = idx[run, arm]
            geo_rows.append({"temperature": t, "geometry": geom, "run": run, "arm": arm,
                             "kd_cosine_weight": r["kd_cosine_weight"], "kd_relation_weight": r["kd_relation_weight"],
                             "selected_epoch": r["selected_epoch"], "params": r["params"],
                             **{f"{split}_{k}": r[f"{split}_{k}"] for split in SPLITS for k in ("acc", "f1", "ece", "correct", "n")},
                             "train_seconds": r["train_seconds"], "latency_ms": r["latency_ms"]})
    write_csv(HERE / "geometry_ablation.csv", geo_rows)
    # Deltas are within temperature: none is the KL-only arm at that temperature.
    for t in TEMPS:
        none = next(r for r in geo_rows if r["temperature"] == t and r["geometry"] == "none")
        for r in geo_rows:
            if r["temperature"] == t:
                r["val_acc_delta_vs_none"] = round(r["val_acc"] - none["val_acc"], 8)
                r["test_acc_delta_vs_none"] = round(r["test_acc"] - none["test_acc"], 8)
    write_csv(HERE / "geometry_ablation.csv", geo_rows)
    temp_rows = []
    for t in TEMPS:
        run = byvar[f"t{t}_full"]["run"]
        for arm in ["CE", "Hard", "KL", "KD"]:
            r = idx[run, arm]
            temp_rows.append({k: r[k] for k in ("arm", "temperature", "selected_epoch", "params", "val_acc", "val_f1",
                                                "val_ece", "test_acc", "test_f1", "test_ece", "train_seconds", "latency_ms")})
    write_csv(HERE / "temperature_controls.csv", temp_rows)
    full = [next(r for r in temp_rows if r["temperature"] == t and r["arm"] == "KD") for t in TEMPS]
    selected = max(full, key=lambda r: (r["val_acc"], r["val_f1"], -r["temperature"]))
    sel_t = selected["temperature"]
    comparisons = []
    def add(name, family, left, right, split):
        ix = d["split"][split]
        delta, lo, hi = paired(logits[left][ix], logits[right][ix], y[ix])
        rr = idx[left[0], left[1]]
        comparisons.append({"comparison": name, "family": family, "split": split, "left": f"{left[0]}:{left[1]}",
                            "right": f"{right[0]}:{right[1]}", "left_acc": rr[f"{split}_acc"],
                            "acc_delta": round(delta, 8), "ci_low": round(lo, 8), "ci_high": round(hi, 8)})
    for t in TEMPS:
        fullrun = byvar[f"t{t}_full"]["run"]
        cosrun = byvar[f"t{t}_cosine_only"]["run"]
        relrun = byvar[f"t{t}_relation_only"]["run"]
        for split in SPLITS:
            for base_arm in ["CE", "Hard", "KL"]:
                add(f"T{t} KD - {base_arm}", "distillation_arms", (fullrun, "KD"), (fullrun, base_arm), split)
            add(f"T{t} both - none", "geometry", (fullrun, "KD"), (fullrun, "KL"), split)
            add(f"T{t} cosine_only - none", "geometry", (cosrun, "KD"), (fullrun, "KL"), split)
            add(f"T{t} relation_only - none", "geometry", (relrun, "KD"), (fullrun, "KL"), split)
            add(f"T{t} both - cosine_only", "geometry", (fullrun, "KD"), (cosrun, "KD"), split)
            add(f"T{t} both - relation_only", "geometry", (fullrun, "KD"), (relrun, "KD"), split)
            add(f"T{t} cosine_only - relation_only", "geometry", (cosrun, "KD"), (relrun, "KD"), split)
    for split in SPLITS:
        for arm in ["KD", "KL"]:
            for tl, tr in [(1, 3), (5, 3), (1, 5)]:
                add(f"{arm} T{tl} - T{tr}", "temperature", (byvar[f"t{tl}_full"]["run"], arm),
                    (byvar[f"t{tr}_full"]["run"], arm), split)
    write_csv(HERE / "paired_comparisons.csv", comparisons)
    # Error analysis for the validation-selected operating point (T5 full KD).
    sel_run = byvar[f"t{sel_t}_full"]["run"]
    ix = d["split"]["test"]
    sel_logits = logits[sel_run, "KD"][ix]
    sel_pred = sel_logits.argmax(1)
    teacher_file = a.runs / "classroom" / "teacher.pt"
    teacher_correct = None
    if teacher_file.exists():
        teacher_pred = load(teacher_file)["logits"]["Teacher"][ix].argmax(1)
        teacher_correct = teacher_pred == y[ix]
    conf = sel_logits.softmax(1)
    error_rows = []
    for j in torch.nonzero(sel_pred != y[ix]).flatten().tolist():
        error_rows.append({"test_index": j, "cifar_row": int(d["rows"][ix][j]),
                           "true_label": NAMES[int(y[ix][j])], "predicted_label": NAMES[int(sel_pred[j])],
                           "predicted_confidence": round(float(conf[j, sel_pred[j]]), 6),
                           "teacher_correct": None if teacher_correct is None else bool(teacher_correct[j])})
    write_csv(HERE / "errors.csv", error_rows)
    selected_metrics = metrics(sel_logits, y[ix])
    # Compare the fresh baseline-configured run with the supplied published baseline.
    reproduction = None
    published = a.runs / "classroom" / "student.pt"
    if published.exists():
        old = load(published)
        fresh = load(a.runs / byvar["t3_full"]["run"] / "student.pt")
        arms_check = {}
        for arm in ARMS:
            arms_check[arm] = {"logits_bitwise_equal": bool(torch.equal(old[arm]["logits"], fresh[arm]["logits"])),
                               "features_bitwise_equal": bool(torch.equal(old[arm]["features"], fresh[arm]["features"])),
                               "history_equal": old[arm]["history"] == fresh[arm]["history"],
                               "epoch": fresh[arm]["epoch"], "params": fresh[arm]["params"]}
        mb = json.loads((a.runs / "classroom" / "manifest.json").read_text(encoding="utf8"))
        mf = json.loads((a.runs / byvar["t3_full"]["run"] / "manifest.json").read_text(encoding="utf8"))
        reproduction = {"fresh_run": byvar["t3_full"]["run"], "published_run": "runs/classroom",
                        "config_equal": mb["config"] == mf["config"], "arms": arms_check,
                        "published_B": mb["done"].get("B"), "fresh_B": mf["done"].get("B")}
        (HERE / "reproduction_check.json").write_text(json.dumps(reproduction, ensure_ascii=False, indent=2), encoding="utf8")
    runtime = None
    if (HERE / "runtime.csv").exists():
        runtime = list(csv.DictReader((HERE / "runtime.csv").open(encoding="utf8")))
    summary = {"module": "B", "experiment_dir": "experiments/D", "training_seed": 42,
               "protocol": {"data": "runs/classroom/features.pt (CIFAR-10 cached features and pixels)",
                            "pixels": "x/255; training augmentation inside lab.distill.augment",
                            "epochs": 24, "batch_labeled": 24, "student_batch_pool": 64, "optimizer": "AdamW",
                            "lr": 0.003, "weight_decay": 0.005, "student_seed": 42 + 313,
                            "selection": "best clean validation accuracy per arm; earliest epoch wins exact ties",
                            "runs": len(reg), "trained_models": len(reg) * len(ARMS), "test_n": len(d["split"]["test"]),
                            "val_n": len(d["split"]["val"]), "threads": 4, "device": "cpu",
                            "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
               "selection_rule_for_ablations": "maximize KD validation accuracy; tie-break validation macro-F1, then lower temperature",
               "selected_temperature": sel_t,
               "temperature_full_kd": full,
               "geometry_ablation": geo_rows,
               "paired_comparisons": comparisons,
               "selected_confusion_matrix_rows_true_cols_pred": selected_metrics["matrix"],
               "selected_error_count": len(error_rows), "class_names": NAMES[:6],
               "reproduction_check": reproduction, "runtime_measurements": runtime,
               "notes": ["The same run contains CE, Hard, KL and KD controls; CE/Hard are temperature-independent.",
                         "geometry none = KL arm; cosine_only/relation_only = KD arm with the other geometry weight zero.",
                         "Paired intervals are 3000-replicate paired bootstrap over the fixed evaluation split (seed 42), not run-to-run variance."]}
    (HERE / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    figdir = HERE / "figures"
    cols = {1: TEAL, 3: OLIVE, 5: GOLD}
    series = []
    for t in TEMPS:
        rr = next(r for r in full if r["temperature"] == t)
        ys = [h["val_acc"] * 100 for h in history_rows if h["variant"] == f"t{t}_full" and h["arm"] == "KD"]
        series.append((f"T={t}  best {ys[rr['selected_epoch'] - 1]:.2f}% (epoch {rr['selected_epoch']})", ys, cols[t]))
    line_chart(figdir / "kd_validation_by_temperature.png", "Knowledge distillation: validation curves for T = 1, 3, 5", series)
    selrows = [next(r for r in geo_rows if r["temperature"] == sel_t and r["geometry"] == g) for g in geom_order]
    grouped_bars(figdir / "geometry_ablation.png", f"Geometry-loss ablation at validation-selected T = {sel_t}",
                 "KD-family students; none = KL only. Accuracy axis starts at 50%.",
                 ["None\n(KL only)", "Cosine\nonly", "Relation\nonly", "Both\n(full KD)"],
                 [r["val_acc"] for r in selrows], [r["test_acc"] for r in selrows], ymin=.5, ymax=.72)
    base_rows = [next(r for r in temp_rows if r["temperature"] == 3 and r["arm"] == arm) for arm in ARMS]
    grouped_bars(figdir / "distillation_controls.png", "Distillation controls at seed 42 (temperature = 3)",
                 "Same student architecture (210,232 parameters), data split and initialization seed.",
                 ["CE\nsupervised", "Hard\npseudo-label", "KL\nsoft logits", "KD\nlogits+geometry"],
                 [r["val_acc"] for r in base_rows], [r["test_acc"] for r in base_rows], ymin=.4, ymax=.72)
    print(json.dumps({"runs": len(reg), "metric_rows": len(metric_rows), "history_rows": len(history_rows),
                      "selected_temperature": sel_t, "geometry_rows": len(geo_rows), "paired_rows": len(comparisons)}, ensure_ascii=False))
    print("Selected T", sel_t, {k: round(selected[k], 6) for k in ("val_acc", "val_f1", "test_acc", "test_f1", "test_ece")})
    for t in TEMPS:
        print("T", t, [(r["geometry"], round(r["val_acc"], 4), round(r["test_acc"], 4)) for r in geo_rows if r["temperature"] == t])


if __name__ == "__main__":
    main()
