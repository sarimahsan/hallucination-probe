# Hallucination Probe: Predicting LLM Hallucination from Hidden States

Can a linear probe on a language model's internal hidden states predict — *before it generates a single answer token* — whether it's about to hallucinate? And does that signal hold up as models scale?

This repo tests that across Qwen2.5-1.5B, 3B, and 7B on TriviaQA.

**TL;DR:** Yes, and the probe's advantage over a cheap output-confidence baseline (entropy + neg-logprob) *grows* with scale: +0.041 AUC at 1.5B → +0.068 at 3B → +0.101 at 7B.

![Delta vs Scale](analysis/delta_vs_scale.png)

## Results

| Model | Total layers | Peak layer | Probe AUC | Baseline AUC | Delta |
|---|---|---|---|---|---|
| Qwen2.5-1.5B | 29 | 15 | 0.784 | 0.743 | +0.041 |
| Qwen2.5-3B | 37 | 16 | 0.759 | 0.691 | +0.068 |
| Qwen2.5-7B | 29 | 19 | 0.754 | 0.653 | +0.101 |

Per-layer AUC curves for each model are in `results/`. All three show the same shape: near-chance at the embedding layer, sharp rise, broad mid-network plateau, taper toward the final layers.

**Headline finding:** as model scale increases, output-confidence baseline AUC *drops* (0.743 → 0.653) while probe AUC stays roughly flat (0.784 → 0.754). Bigger models' raw token-level confidence becomes a noisier proxy for correctness, but the internal hidden-state signal doesn't degrade at the same rate — making the hidden-state probe relatively more valuable at scale.

Full writeup with methodology and interpretation: [link to blog post / HF blog].

## Repo structure

```
hallucination-probe/
├── README.md
├── models/
│   ├── qwen_1_5b/
│   │   ├── extract_states.py   # extraction of prompt hidden states
│   │   ├── train_probe.py      # Logistic Regression probe training & baselines
│   │   └── plot_auc.py         # plot layer-wise AUC vs accuracy
│   ├── qwen_3b/
│   │   ├── extract_states.py
│   │   ├── train_probe.py
│   │   └── plot_auc.py
│   └── qwen_7b/
│       ├── extract_states.py
│       ├── train_probe.py
│       └── plot_auc.py
├── results/
│   ├── summary_Qwen2.5-1.5B-Instruct.json
│   ├── summary_Qwen2.5-3B-Instruct.json
│   ├── summary_Qwen2.5-7B-Instruct.json
│   ├── auc_curve_Qwen2.5-1.5B-Instruct.png
│   ├── auc_curve_Qwen2.5-3B-Instruct.png
│   ├── auc_curve_Qwen2.5-7B-Instruct.png
│   └── delta_vs_scale.png
├── analysis/
│   └── delta_vs_scale.py       # reads the summary JSONs, produces the headline chart
├── requirements.txt
├── .gitignore
└── LICENSE
```

For each model, the pipeline is divided into three components:
1. `extract_states.py`: Loads the model, runs greedy generation on 3,000 TriviaQA questions, grades correctness (robustly handling empty/invalid output strings), and extracts last-prompt-token hidden states across every layer.
2. `train_probe.py`: Trains one logistic-regression probe per layer, evaluates an output-confidence baseline (entropy + neg-logprob of the first generated token), and saves a JSON summary.
3. `plot_auc.py`: Generates the AUC/accuracy plot from the saved JSON.

## Method

- **Dataset:** TriviaQA (`rc.nocontext`), 3,000 questions, validation split
- **Grading:** normalized substring match against gold answer + aliases (guarded against empty string false-positives)
- **Hidden states:** captured at the last prompt token, *before* any answer token is generated — the probe is genuinely predictive, not reading off already-generated text
- **Probe:** logistic regression, one per layer, `class_weight="balanced"`
- **Baseline:** logistic regression on entropy and negative log-probability of the first generated token (the cheapest possible output-confidence signal)
- **Split:** 80/20 train/test, stratified, `random_state=42`, same split reused for probe and baseline for a fair comparison

## Reproducing

```bash
pip install -r requirements.txt

# Extract hidden states & responses
python models/qwen_7b/extract_states.py

# Train probes and evaluate
python models/qwen_7b/train_probe.py

# Plot metrics
python models/qwen_7b/plot_auc.py

# Generate comparison chart across scales
python analysis/delta_vs_scale.py
```

Each script needs a GPU (tested on T4 / P100). 7B needs more VRAM headroom than 1.5B/3B.

## Artifacts on Hugging Face

- **Model:** [sarimahsan101/hallucination-probe-qwen2.5-7b](#) — trained layer-19 logistic-regression probe for Qwen2.5-7B-Instruct
- **Dataset:** [sarimahsan101/hallucination-probe-qwen2.5-7b-data](#) — 500-sample stratified subset (hidden states at layer 19, labels, entropy, neg-logprob)

## Limitations

- Single model family (Qwen2.5) — not yet tested on Llama, Mistral, etc.
- Single dataset (TriviaQA) — short factual QA only
- Three scale points — a wider sweep would make the scaling trend more convincing
- Greedy decoding only
- Correlational, not causal — a probe finding a linear direction doesn't prove that direction *causes* hallucination; see Next Steps

## Next steps

- Activation steering: subtract the learned direction at generation time, measure if hallucination rate actually drops
- Cross-family generalization: Llama-3.2, Mistral
- More scale points (0.5B, 14B+)
- Additional datasets (NQ-open, PopQA)

## License

MIT (see `LICENSE`)
