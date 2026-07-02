import os
import json
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, "../../results")
SUMMARY_PATH = os.path.join(RESULTS_DIR, f"summary_{MODEL_NAME.split('/')[-1]}.json")

# ---------------------------------------------------------------------------
# LOAD SUMMARY
# ---------------------------------------------------------------------------
if not os.path.exists(SUMMARY_PATH):
    raise FileNotFoundError(f"Summary file not found at {SUMMARY_PATH}. Please run train_probe.py first.")

with open(SUMMARY_PATH, "r") as f:
    summary = json.load(f)

layers = [res["layer"] for res in summary["layer_results"]]
aucs = [res["auc"] for res in summary["layer_results"]]
accs = [res["acc"] for res in summary["layer_results"]]
best_layer = summary["best_layer"]
best_auc = summary["best_auc"]

# ---------------------------------------------------------------------------
# PLOT AUC vs LAYER CURVE
# ---------------------------------------------------------------------------
fig, ax1 = plt.subplots(figsize=(10, 6))

color1 = "tab:blue"
ax1.set_xlabel("Layer")
ax1.set_ylabel("AUC", color=color1)
ax1.plot(layers, aucs, marker="o", color=color1, label="AUC")
ax1.axvline(best_layer, color="gray", linestyle="--", alpha=0.6)
ax1.annotate(
    f"Best layer {best_layer}\nAUC={best_auc:.3f}",
    xy=(best_layer, best_auc),
    xytext=(best_layer + 1, best_auc - 0.05),
    fontsize=9,
)
ax1.tick_params(axis="y", labelcolor=color1)
ax1.set_ylim(0.45, 1.0)

# Secondary axis for accuracy
ax2 = ax1.twinx()
color2 = "tab:red"
ax2.set_ylabel("Accuracy", color=color2)
ax2.plot(layers, accs, marker="x", linestyle="--", color=color2, alpha=0.5, label="Accuracy")
ax2.tick_params(axis="y", labelcolor=color2)

plt.title(f"Hallucination Probe: AUC by Layer ({MODEL_NAME})")
fig.tight_layout()

out_path = os.path.join(RESULTS_DIR, f"auc_curve_{MODEL_NAME.split('/')[-1]}.png")
plt.savefig(out_path, dpi=200, bbox_inches="tight")
print(f"Saved plot to {out_path}")
plt.close()
