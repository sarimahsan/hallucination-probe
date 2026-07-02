import os
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(SCRIPT_DIR, "../../data/extracted_data_1_5B.npz")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "../../results")

# ---------------------------------------------------------------------------
# LOAD EXTRACTED DATA
# ---------------------------------------------------------------------------
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Extracted data not found at {DATA_PATH}. Please run extract_states.py first.")

print(f"Loading data from {DATA_PATH}...")
data = np.load(DATA_PATH)
X = data["X"]                  # (N, num_layers, hidden_dim)
X_entropy = data["X_entropy"]  # (N, 1)
X_neglogprob = data["X_neglogprob"]  # (N, 1)
y = data["y"]                  # (N,)

num_layers = X.shape[1]
print(f"Loaded {len(y)} examples. Hidden states shape: {X.shape}")

# ---------------------------------------------------------------------------
# TRAIN / TEST SPLIT
# ---------------------------------------------------------------------------
X_train_idx, X_test_idx = train_test_split(
    np.arange(len(y)), test_size=0.2, stratify=y, random_state=42
)

# ---------------------------------------------------------------------------
# TRAIN ONE LINEAR PROBE PER LAYER
# ---------------------------------------------------------------------------
results = []
print("\nTraining linear probes per layer...")
for layer in range(num_layers):
    X_layer = X[:, layer, :]
    X_train, X_test = X_layer[X_train_idx], X_layer[X_test_idx]
    y_train, y_test = y[X_train_idx], y[X_test_idx]

    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(X_train, y_train)

    probs = clf.predict_proba(X_test)[:, 1]
    preds = clf.predict(X_test)

    auc = roc_auc_score(y_test, probs)
    acc = accuracy_score(y_test, preds)
    results.append((layer, auc, acc))
    print(f"Layer {layer:2d}: AUC={auc:.3f}  Acc={acc:.3f}")

best_layer, best_auc, best_acc = max(results, key=lambda r: r[1])
print(f"\nBest layer: {best_layer} (AUC={best_auc:.3f}, Acc={best_acc:.3f})")
print("Baseline (majority class) accuracy:", max(y.mean(), 1 - y.mean()))

# ---------------------------------------------------------------------------
# BASELINE COMPARISON
# ---------------------------------------------------------------------------
def eval_baseline(X_feat, name):
    X_train, X_test = X_feat[X_train_idx], X_feat[X_test_idx]
    y_train, y_test = y[X_train_idx], y[X_test_idx]

    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(X_train, y_train)

    probs = clf.predict_proba(X_test)[:, 1]
    preds = clf.predict(X_test)

    auc = roc_auc_score(y_test, probs)
    acc = accuracy_score(y_test, preds)
    print(f"{name:20s}: AUC={auc:.3f}  Acc={acc:.3f}")
    return auc, acc

print("\n=== Baseline comparison ===")
entropy_auc, entropy_acc = eval_baseline(X_entropy, "Entropy only")
neglogprob_auc, neglogprob_acc = eval_baseline(X_neglogprob, "Neg-logprob only")

X_combined_baseline = np.concatenate([X_entropy, X_neglogprob], axis=1)
combined_auc, combined_acc = eval_baseline(X_combined_baseline, "Entropy+Neglogprob")

best_baseline_auc = max(entropy_auc, neglogprob_auc, combined_auc)
print(f"\n{'Best hidden-state probe':20s}: AUC={best_auc:.3f}  Acc={best_acc:.3f}  (layer {best_layer})")
print(f"{'Best output baseline':20s}: AUC={best_baseline_auc:.3f}")
print(f"Delta (probe - baseline): {best_auc - best_baseline_auc:+.3f}")

# ---------------------------------------------------------------------------
# SAVE SUMMARY
# ---------------------------------------------------------------------------
os.makedirs(RESULTS_DIR, exist_ok=True)
summary = {
    "model": MODEL_NAME,
    "num_layers": num_layers,
    "best_layer": int(best_layer),
    "best_layer_ratio": best_layer / (num_layers - 1),
    "best_auc": float(best_auc),
    "best_acc": float(best_acc),
    "baseline_entropy_auc": float(entropy_auc),
    "baseline_neglogprob_auc": float(neglogprob_auc),
    "baseline_combined_auc": float(combined_auc),
    "n_samples": len(y),
    "hallucination_rate": float(y.mean()),
    "layer_results": [{"layer": r[0], "auc": r[1], "acc": r[2]} for r in results]
}

out_json = os.path.join(RESULTS_DIR, f"summary_{MODEL_NAME.split('/')[-1]}.json")
with open(out_json, "w") as f:
    json.dump(summary, f, indent=2)
print(f"\nSaved summary to {out_json}")
