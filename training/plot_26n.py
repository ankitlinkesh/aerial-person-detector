import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = r".\runs"
# fixed categorical order from the reference palette (slots 1-3), light surface
RUNS = [
    ("ICG nadir (100 ep, 640 px)", R + r"\icg_n_640\results.csv", "#2a78d6"),
    ("VisDrone (40 ep, 640 px)", R + r"\vis_n_640\results.csv", "#eb6834"),
    ("Night video, pseudo-labels (10 ep, 1280 px)", R + r"\night_n_1280\results.csv", "#1baf7a"),
]
PANELS = [
    ("train/box_loss", "Train box loss"), ("train/cls_loss", "Train cls loss"),
    ("val/box_loss", "Val box loss"), ("val/cls_loss", "Val cls loss"),
    ("metrics/precision(B)", "Precision"), ("metrics/recall(B)", "Recall"),
    ("metrics/mAP50(B)", "mAP50"), ("metrics/mAP50-95(B)", "mAP50-95"),
]
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"


def load(path):
    rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(path))]
    return rows


fig, axes = plt.subplots(2, 4, figsize=(17, 8), facecolor=SURFACE)
for ax, (key, title) in zip(axes.flat, PANELS):
    ax.set_facecolor(SURFACE)
    for name, path, color in RUNS:
        rows = load(path)
        ax.plot([int(float(r["epoch"])) for r in rows], [float(r[key]) for r in rows], color=color, lw=2, label=name)
    ax.set_title(title, color=INK, fontsize=12, loc="left")
    ax.set_xlabel("epoch", color=MUTED, fontsize=9)
    ax.grid(True, color=GRID, lw=0.8)
    ax.tick_params(colors=MUTED, labelsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
handles, labels = axes.flat[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=11, labelcolor=INK)
fig.suptitle("yolo26n training curves (each curve is scored on its own dataset's validation split)", color=MUTED, fontsize=10, y=0.945)
fig.tight_layout(rect=(0, 0, 1, 0.92))
out = r".\runs\yolo26n_training_graphs.png"
fig.savefig(out, dpi=130, facecolor=SURFACE)
print(out)
