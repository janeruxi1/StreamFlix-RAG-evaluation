"""Error analysis for the fine-tuned Banking77 intent classifier.

    python scripts/make_routing_error_figure.py  ->  reports/figures/11_routing_error_analysis.png

Reads the cached test predictions (no training, no API key) and draws, for the
fine-tuned BGE-small router: the 15 lowest-F1 intents, and the most-confused
intent pairs. Prints the headline numbers used in the README and routing note.
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, accuracy_score

# --- shared README figure style ---------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 12, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.facecolor": "white", "savefig.facecolor": "white",
    "xtick.major.size": 0, "ytick.major.size": 0,
})

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "reports" / "metrics"
ARM, SEED = "finetune", "0"

labels = json.loads((ROOT / "data" / "routing" / "categories.json").read_text())
name2id = {n: i for i, n in enumerate(labels)}

# true labels in test-row (idx) order
y_true_by_idx = {}
with open(ROOT / "data" / "routing" / "test.csv", encoding="utf-8") as f:
    for i, row in enumerate(csv.DictReader(f)):
        y_true_by_idx[i] = name2id[row["category"]]

# cached predictions for the fine-tuned arm, seed 0, test split
pred_by_idx = {}
with open(M / "11_routing_predictions.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row["arm"] == ARM and row["seed"] == SEED and row["split"] == "test":
            pred_by_idx[int(row["idx"])] = int(row["pred"])

idx = sorted(pred_by_idx)
y_true = np.array([y_true_by_idx[i] for i in idx])
y_pred = np.array([pred_by_idx[i] for i in idx])

acc = accuracy_score(y_true, y_pred)
macro = f1_score(y_true, y_pred, average="macro", labels=list(range(len(labels))), zero_division=0)
per = f1_score(y_true, y_pred, average=None, labels=list(range(len(labels))), zero_division=0)
support = Counter(y_true.tolist())

print(f"n_test={len(idx)}  accuracy={acc:.4f}  macro_f1={macro:.4f}")

# 15 lowest-F1 intents (break ties by larger support, so they are worth fixing)
order = sorted(range(len(labels)), key=lambda c: (per[c], -support.get(c, 0)))
worst = order[:15]

# most-confused pairs
conf = Counter()
for t, p in zip(y_true, y_pred):
    if t != p:
        conf[(int(t), int(p))] += 1
top_pairs = conf.most_common(12)

def short(name, n=26):
    s = name.replace("_", " ")
    return s if len(s) <= n else s[: n - 1] + "…"

print("lowest-F1 intents:")
for c in worst:
    print(f"  {labels[c]:40s} F1={per[c]:.2f}  support={support.get(c,0)}")
print("top confusions (true -> pred, count):")
for (t, p), n in top_pairs:
    print(f"  {labels[t]} -> {labels[p]}: {n}")

fig, (axL, axR) = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1, 1.05]})

# left: lowest F1
wc = list(reversed(worst))
axL.barh([short(labels[c]) for c in wc], [per[c] for c in wc], color=BLUE, height=0.72)
axL.set_xlim(0, 1)
axL.set_xlabel("per-intent F1 (test)")
axL.set_title(f"Where it struggles: 15 lowest-F1 intents of 77\n(overall accuracy {acc*100:.1f}%, macro-F1 {macro:.3f})")
for c, y in zip(wc, range(len(wc))):
    axL.text(per[c] + 0.015, y, f"{per[c]:.2f}", va="center", ha="left", fontsize=9, color=MUTED)

# right: confusions
pairs = list(reversed(top_pairs))
plabels = [f"{short(labels[t],22)}  →  {short(labels[p],22)}" for (t, p), _ in pairs]
counts = [n for _, n in pairs]
axR.barh(plabels, counts, color=ORANGE, height=0.72)
axR.set_xlabel("misrouted tickets")
axR.set_title("Most-confused intent pairs (true → predicted)")
axR.set_xlim(0, max(counts) * 1.18)
for y, n in zip(range(len(counts)), counts):
    axR.text(n + max(counts) * 0.02, y, str(n), va="center", ha="left", fontsize=9, color=MUTED)

fig.tight_layout(w_pad=3)
out = ROOT / "reports" / "figures" / "11_routing_error_analysis.png"
fig.savefig(out, dpi=160, bbox_inches="tight")
print("wrote", out.name)
