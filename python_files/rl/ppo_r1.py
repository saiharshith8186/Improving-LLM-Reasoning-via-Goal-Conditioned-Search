import re
import math
import random
import torch
import torch.nn as nn
from types import SimpleNamespace
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from trl import AutoModelForCausalLMWithValueHead, PPOConfig, PPOTrainer, create_reference_model
import os

# Clear cache
torch.cuda.empty_cache()

# --- Configuration & Constants ---
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPT_SUFFIX = ' '  # kept for compatibility; not used for boundary detection
BATCH_SIZE = 2
MAX_LENGTH = 256
PPO_EPOCHS = 10

generation_kwargs = {
    "max_new_tokens": 256,
    "temperature": 0.2,
    "top_p": 0.95,
    "do_sample": True,
}

# --- Device Selection ---
device = "cuda1" if torch.cuda.is_available() else "cpu"
print("device:", device)

# --- Helpers retained (numeric unused here, kept for completeness) ---

def extract_numeric_from_response(response_text: str):
    if "####" in response_text:
        tail = response_text.split("####")[-1]
        tail = tail.strip()
        tail = re.split(r"[\.\n]", tail)[0].strip()
        tail = tail.replace(",", "")
        m = re.search(r"-?\d+\.?\d*", tail)
        if m:
            return m.group(0)
        return tail if tail != "" else None
    return None

def numeric_match_reward(pred_str, gold_str, tolerance=1e-3):
    if pred_str is None or gold_str is None:
        return 0.0
    try:
        p = float(pred_str); g = float(gold_str)
        return 1.0 if abs(p - g) <= tolerance else 0.0
    except Exception:
        return 1.0 if pred_str.strip() == gold_str.strip() else 0.0

# --- Dataset Preparation (OpenR1 partial-trace correctness) ---

R1_CFG = "default"
MAX_SAMPLES = 10000
QUERY_STOP = " ####"  # explicit boundary appended to every prompt

def pick_prefix(text, min_chars=200, max_chars=1200):
    if not text:
        return ""
    cut_hi = min(len(text), max_chars)
    cut_lo = min(len(text), min_chars)
    k = cut_hi if cut_lo >= cut_hi else random.randint(cut_lo, cut_hi)
    nl = text.rfind("\n", 0, k)
    return text[: (nl if nl != -1 and nl >= cut_lo // 2 else k)].strip()

def normalize_gen_text(gen):
    if gen is None:
        return ""
    if isinstance(gen, dict):
        for k in ("content", "text", "generation", "output"):
            if k in gen and isinstance(gen[k], str):
                return gen[k]
        return str(gen)
    return str(gen)

def get_per_gen_correct(example, i):
    for key in ("correctness_math_verify", "is_correct_math_verify", "math_verify_correct"):
        arr = example.get(key)
        if isinstance(arr, (list, tuple)) and i < len(arr):
            val = arr[i]
            if val is not None:
                return bool(val)
    for key in ("correctness_llama", "llama_judge_correct", "is_correct"):
        arr = example.get(key)
        if isinstance(arr, (list, tuple)) and i < len(arr):
            val = arr[i]
            if val is not None:
                return bool(val)
    return None

def _emit_from_example(example):
    out_q, out_y = [], []
    problem = (example.get("problem") or example.get("question") or "").strip()
    gens = example.get("generations") or example.get("samples") or []
    if isinstance(gens, dict):
        for k in ("text", "contents", "content", "outputs"):
            if k in gens:
                gens = gens[k]
                break
    if not isinstance(gens, (list, tuple)):
        gens = [gens]

    for i, gen in enumerate(gens):
        gen_text = normalize_gen_text(gen)
        is_correct = get_per_gen_correct(example, i)
        if is_correct is None:
            continue
        prefix = pick_prefix(gen_text)
        prompt = (
            problem
            + "\n\nPartial reasoning so far:\n"
            + prefix
            + "\n\nQuestion: Based ONLY on the partial reasoning above, will this line of reasoning "
              "lead to the correct final answer?\n"
              "Reply strictly with only YES or NO after \"####\"."
            + QUERY_STOP
        )
        out_q.append(prompt)
        out_y.append(1 if is_correct else 0)
    return out_q, out_y

def make_examples(batch):
    queries, labels = [], []
    n = len(batch[next(iter(batch))])  # batch size by any key
    for j in range(n):
        example = {k: batch[k][j] for k in batch}
        q, y = _emit_from_example(example)
        queries.extend(q)
        labels.extend(y)
    return {"query": queries, "label": labels}

print("Loading OpenR1-Math-220k ...")
r1 = load_dataset("open-r1/OpenR1-Math-220k", R1_CFG, split="train")

# IMPORTANT: batched=True so returned lists are unfolded into new rows
ds = r1.map(make_examples, batched=True, remove_columns=r1.column_names)

if MAX_SAMPLES:
    ds = ds.select(range(min(MAX_SAMPLES, len(ds))))
print("Prepared samples:", len(ds))

# exact lookup for reward
LABEL_BY_QUERY = {ex["query"]: ex["label"] for ex in ds}

# --- Reward Model Definition ---

def parse_yes_no_after_hashes(text: str):
    if "####" not in text:
        return None
    tail = text.split("####")[-1].strip().lower()
    token = re.split(r"[\s\.\n\r!?,;:]", tail)[0]
    if token in {"yes", "y", "true", "correct", "1"}:
        return 1
    if token in {"no", "n", "false", "incorrect", "0"}:
        return 0
    return None

def simple_gsm8k_scoring(decoded_text: str):
    # identify exact prompt boundary we appended
    pos = decoded_text.find(QUERY_STOP)
    if pos == -1:
        return 0.0
    query_key = decoded_text[: pos + len(QUERY_STOP)]
    gold = LABEL_BY_QUERY.get(query_key, None)
    if gold is None:
        return 0.0
    pred = parse_yes_no_after_hashes(decoded_text)
    if pred is None:
        return 0.0
    return 1.0 if int(pred) == int(gold) else 0.0

class RuleRewardModel(nn.Module):
    """
    TRL-compatible rule-based reward model.
    Provides the .pretrained_model and .score() interfaces expected by PPOTrainer.
    """
    def __init__(self, tokenizer, scoring_fn):
        super().__init__()
        self.tokenizer = tokenizer
        self.scoring_fn = scoring_fn

        self.config = None
        self.base_model_prefix = "pretrained_model"
        self.pretrained_model = self._DummyBackbone()

    class _DummyBackbone(nn.Module):
        def forward(self, input_ids=None, attention_mask=None, **kwargs):
            batch, seq = input_ids.shape
            hidden = torch.zeros(batch, seq, 1, device=input_ids.device)
            return SimpleNamespace(hidden_states=[hidden])

    def forward(self, input_ids, attention_mask=None):
        decoded = self.tokenizer.batch_decode(input_ids, skip_special_tokens=True)
        scores = [self.scoring_fn(text) for text in decoded]
        scores_t = torch.tensor(scores, dtype=torch.float32, device=input_ids.device)
        return {"scores": scores_t}

    def score(self, hidden_states):
        batch, seq, _ = hidden_states.shape
        return torch.zeros(batch, seq, 1, device=hidden_states.device)

# --- Model & Tokenizer Initialization ---

torch_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
tokenizer.padding_side = "left"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id

print(f"pad_token_id: {tokenizer.pad_token_id}, vocab_size: {len(tokenizer)}")

reward_model = RuleRewardModel(tokenizer, scoring_fn=simple_gsm8k_scoring)
reward_model.base_model_prefix = "pretrained_model"

policy_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    trust_remote_code=True,
    torch_dtype=torch_dtype,
)
policy_model.config.return_dict = True
policy_model.config.pad_token_id = tokenizer.pad_token_id

value_model = AutoModelForCausalLMWithValueHead.from_pretrained(
    MODEL_ID,
    trust_remote_code=True,
    torch_dtype=torch_dtype,
)
value_model.base_model_prefix = "pretrained_model"
value_model.config.return_dict = True
value_model.config.pad_token_id = tokenizer.pad_token_id
value_model.pretrained_model.config.pad_token_id = tokenizer.pad_token_id
value_model.score = value_model.v_head

ref_model = create_reference_model(policy_model)

# --- PPO Training Setup (UNCHANGED) ---

os.environ["WANDB_DISABLED"] = "true"

ppo_args_dict = {
    "per_device_train_batch_size": 32,
    "per_device_eval_batch_size": 32,
    "gradient_accumulation_steps": 1,
    "num_train_epochs": 100,
    "response_length": 256,
    "temperature": 0.2,
    "kl_estimator": "k3",
    "kl_coef": 0.02,
    "whiten_rewards": False,
    "num_ppo_epochs": 1,
    "num_mini_batches": 32,
    # "num_sample_generations":0,
}
ppo_config = PPOConfig(**ppo_args_dict)

def tokenize_fn(examples):
    return tokenizer(
        examples["query"],
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
    )

tokenized_ds = ds.map(
    tokenize_fn,
    batched=True,
    remove_columns=["query", "label"],
)

print(tokenized_ds.column_names)

ppo_trainer = PPOTrainer(
    args=ppo_config,
    processing_class=tokenizer,
    model=policy_model,
    ref_model=ref_model,
    reward_model=reward_model,
    train_dataset=tokenized_ds,
    value_model=value_model,
    data_collator=None,
    eval_dataset=tokenized_ds,
)

print("PPOTrainer created:", ppo_trainer)

# --- Start Training ---
ppo_trainer.train()

# --- Save locally & push to Hugging Face Hub ---

from huggingface_hub import create_repo, upload_folder

save_dir = "./ppo_qwen25_rl_trained_test"
os.makedirs(save_dir, exist_ok=True)

# Save policy (bundle tokenizer + GenerationConfig for plug-and-play)
policy_out = f"{save_dir}/policy_model"
os.makedirs(policy_out, exist_ok=True)
policy_model.save_pretrained(policy_out)
tokenizer.save_pretrained(policy_out)
GenerationConfig(**generation_kwargs).save_pretrained(policy_out)

# Save value model separately
value_out = f"{save_dir}/value_model"
os.makedirs(value_out, exist_ok=True)
value_model.save_pretrained(value_out)

print(f"Saved to: {save_dir}")

# --- Push to Hugging Face Hub ---
# Ensure you're logged in: `huggingface-cli login` or set HUGGINGFACE_HUB_TOKEN
policy_repo = "Sreevishakh/ppo_qwen25_rl_trained_test-policy"
value_repo  = "Sreevishakh/ppo_qwen25_rl_trained_test-value"

create_repo(policy_repo, private=True, exist_ok=True)
create_repo(value_repo,  private=True, exist_ok=True)

upload_folder(repo_id=policy_repo, folder_path=policy_out)  # includes tokenizer & GenerationConfig
upload_folder(repo_id=value_repo,  folder_path=value_out)

print(f"Pushed policy to https://huggingface.co/{policy_repo}")
print(f"Pushed value  to https://huggingface.co/{value_repo}")
