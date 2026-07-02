import os
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import numpy as np
import re
from tqdm import tqdm

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_SAMPLES = 3000
MAX_NEW_TOKENS = 32

# ---------------------------------------------------------------------------
# LOAD MODEL & TOKENIZER
# ---------------------------------------------------------------------------
print(f"Loading model {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    output_hidden_states=True,
).to(DEVICE)
model.eval()

# ---------------------------------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------------------------------
print("Loading trivia_qa dataset...")
ds = load_dataset("trivia_qa", "rc.nocontext", split=f"validation[:{N_SAMPLES}]")

def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def is_correct(generated: str, gold_answers: list[str]) -> bool:
    gen_norm = normalize(generated)
    if not gen_norm:
        return False
    return any(normalize(g) in gen_norm or gen_norm in normalize(g) for g in gold_answers)

def process_question(question: str) -> tuple[str, float, float, np.ndarray]:
    messages = [{"role": "user", "content": f"Answer in a few words: {question}"}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        out_states = model(**inputs, output_hidden_states=True)
        last_token_states = [layer[0, -1, :].float().cpu().numpy() for layer in out_states.hidden_states]
        hidden_states = np.stack(last_token_states)  # (num_layers, hidden_dim)

    with torch.no_grad():
        out_gen = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            output_scores=True,
            return_dict_in_generate=True,
        )

    new_tokens = out_gen.sequences[0, inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True)

    if len(new_tokens) == 0:
        entropy = 0.0
        neg_logprob = 0.0
    else:
        first_token_logits = out_gen.scores[0][0]
        probs = F.softmax(first_token_logits.float(), dim=-1)
        entropy = -(probs * torch.log(probs + 1e-12)).sum().item()

        first_token_id = new_tokens[0].item()
        neg_logprob = -torch.log(probs[first_token_id] + 1e-12).item()

    return answer, entropy, neg_logprob, hidden_states

# ---------------------------------------------------------------------------
# EXTRACTION LOOP
# ---------------------------------------------------------------------------
X = []
X_entropy = []
X_neglogprob = []
y = []

for ex in tqdm(ds, desc="Extracting model states"):
    question = ex["question"]
    gold_answers = ex["answer"]["aliases"] + [ex["answer"]["value"]]

    answer, entropy, neg_logprob, hidden = process_question(question)
    label = 0 if is_correct(answer, gold_answers) else 1

    X.append(hidden)
    X_entropy.append(entropy)
    X_neglogprob.append(neg_logprob)
    y.append(label)

X = np.stack(X)
X_entropy = np.array(X_entropy).reshape(-1, 1)
X_neglogprob = np.array(X_neglogprob).reshape(-1, 1)
y = np.array(y)

# Save extracted states
os.makedirs("data", exist_ok=True)
output_file = "data/extracted_data_1_5B.npz"
np.savez_compressed(
    output_file,
    X=X,
    X_entropy=X_entropy,
    X_neglogprob=X_neglogprob,
    y=y
)
print(f"\nExtraction complete. Saved data to {output_file}")
print(f"Dataset size: {len(y)}, Hallucination rate: {y.mean():.2%}")
