from pathlib import Path
import csv
import torch
NAMES = ["airplane", "automobile", "bird", "cat", "dog", "truck", "deer", "frog", "horse", "ship"]
for retain in (90, 95, 99):
	root = Path(f"runs/d{retain}")
	d = torch.load(root / "features.pt", map_location="cpu", weights_only=False)
	r = torch.load(root / "reject.pt", map_location="cpu", weights_only=False)
	ood = d["split"]["ood"]
	with (root / "per_class_D.csv").open("w", newline="", encoding="utf-8") as f:
		w = csv.writer(f)
		w.writerow(["model", "rule", "class", "n", "false_accept_count", "false_accept_rate"])
		for model, rules in r.items():
			for rule, row in rules.items():
				for c in range(6, 10):
					idx = ood[d["y"][ood] == c]
					bad = int((row["scores"][idx] >= row["threshold"]).sum())
					w.writerow([model, rule, NAMES[c], len(idx), bad, bad / len(idx)])
	from PIL import Image
	test = d["split"]["test"]
	folder = root / "D_errors"
	folder.mkdir(exist_ok=True)
	with (root / "errors_D.csv").open("w", newline="", encoding="utf-8") as f:
		w = csv.writer(f)
		w.writerow(["model", "rule", "error", "truth", "cifar_test_id", "score", "threshold", "image"])
		for model, rules in r.items():
			for rule, row in rules.items():
				s, t = row["scores"], row["threshold"]
				groups = [("false_accept", ood[(d["y"][ood] == c) & (s[ood] >= t)]) for c in range(6, 10)]
				groups.append(("false_reject", test[s[test] < t]))
				for kind, ids in groups:
					for i in ids[:1]:
						i = int(i)
						fid = int(d["rows"][i]) - 50000
						name = str(fid) + ".png"
						Image.fromarray(d["x"][i].permute(1, 2, 0).cpu().numpy()).save(folder / name)
						w.writerow([model, rule, kind, NAMES[int(d["y"][i])], fid, float(s[i]), float(t), "D_errors/" + name])
