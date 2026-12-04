import os
import re
import math
import random
import torch
import torch.nn as nn
from datasets import load_dataset, Dataset
import pdb
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSequenceClassification, StoppingCriteria, StoppingCriteriaList
from trl import AutoModelForCausalLMWithValueHead, create_reference_model, PPOTrainer, PPOConfig

os.environ["TRL_EXPERIMENTAL_SILENCE"] = "1"

# base_model_id = "Qwen/Qwen3-4B-Thinking-2507"  # tiny, good for PPO toy runs
base_model_id = "Qwen/Qwen3-0.6B"  # tiny, good for PPO toy runs

tokenizer = AutoTokenizer.from_pretrained(base_model_id, use_fast=True)

# Clear cache
torch.cuda.empty_cache()

# --- Device Selection ---
device = "cuda:0" if torch.cuda.is_available() else "cpu"
print("device:", device)

ds = load_dataset("open-r1/OpenR1-Math-220k", split="train")

# Keep only the first 100 base examples
n_keep = 100
ds_small = ds.select(range(min(n_keep, len(ds))))

def per_gen_records(example):
    """Yield one record per generation with (problem, partial_generation, is_correct)."""
    gens = example.get("generations") or []
    cmv  = example.get("correctness_math_verify") or []
    cll  = example.get("correctness_llama") or []

    # Prefer Math Verify correctness; fallback to Llama judge if missing
    for i, gen_text in enumerate(gens):
        is_correct = None
        if i < len(cmv) and cmv[i] is not None:
            is_correct = bool(cmv[i])
        elif i < len(cll) and cll[i] is not None:
            is_correct = bool(cll[i])

        # The "problem" text is provided; if absent, you could also build it from messages[?]['content'].
        yield {
            # "uuid": example.get("uuid"),
            "problem": example.get("problem"),
            "partial_generation": gen_text,   # full trace text; you can later prefix-chunk this if desired
            "is_correct": is_correct,
            # "source": example.get("source"),
            # "problem_type": example.get("problem_type"),
            # "question_type": example.get("question_type"),
        }

# Build a flat Dataset with one row per generation
def generator():
    for ex in ds_small:
        for row in per_gen_records(ex):
            yield row

flat = Dataset.from_generator(generator)

# Example: separate positives/negatives for policy/reward shaping
pos = flat.filter(lambda x: x["is_correct"] is True)
neg = flat.filter(lambda x: x["is_correct"] is False)
# print("#pos:", len(pos), "| #neg:", len(neg))

def make_query(ex):
    q = ex["problem"] or ""
    think = ex["partial_generation"] or ""
    return {
        "query": f"<question>{q}</question><think>{think}</think>",
        "target_label": 1 if ex["is_correct"] is True else 0 if ex["is_correct"] is False else -1,  # -1 = unknown
    }

ppo_rows = [make_query(x) for x in flat if x.get("is_correct") is not None]
ppo_ds = Dataset.from_list(ppo_rows)

if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

# Tokenize INTO input_ids/attention_mask (lists, not tensors)
def tokenize_row(ex):
    enc = tokenizer(
        ex["query"],
        add_special_tokens=True,
        truncation=True,
        max_length=1024,
        padding=False,              # pad later in the collator via tokenizer.pad()
        return_attention_mask=True,
    )
    return {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        # keep these if you use them in reward shaping
        "query": ex["query"],
        "target_label": int(ex["target_label"]),
    }

ppo_ds = ppo_ds.map(tokenize_row, remove_columns=[])  # keep all keys

# Optional: make sure HF dataloader turns these into torch tensors
# (PPOTrainer will then do data["input_ids"].to(device) without KeyError)
ppo_ds.set_format(
    type="torch",
    columns=["input_ids", "attention_mask", "target_label"],
)

# specials = ["<question>", "</question>", "<think>", "</think>", "<reason>", "</reason>", "<answer>", "</answer>"]
# tokenizer.add_special_tokens({"additional_special_tokens": list(set(specials))})

policy = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    device_map="cuda:0",  # spread across GPUs if you have multiple; otherwise single GPU/CPU
)

# keep tags intact in the LM head
# policy._load_pretrained_model.resize_token_embeddings(len(tokenizer))

# # Optional but helpful without LoRA: reduce activation memory
# policy.pretrained_model.gradient_checkpointing_enable()

policy.config.return_dict = True
policy.config.pad_token_id = tokenizer.pad_token_id

# Frozen reference for KL control
ref_policy = create_reference_model(policy)

value_model = AutoModelForCausalLMWithValueHead.from_pretrained(
    base_model_id,
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    device_map="cuda:0",
)
value_model.base_model_prefix = "pretrained_model"
value_model.config.return_dict = True
value_model.config.pad_token_id = tokenizer.pad_token_id
value_model.pretrained_model.config.pad_token_id = tokenizer.pad_token_id
value_model.score = value_model.v_head

reward_model = AutoModelForSequenceClassification.from_pretrained(
    base_model_id,
    num_labels=1,
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    device_map="cuda:0",
)
reward_model.config.return_dict = True
# ensure pad id is set
if reward_model.config.pad_token_id is None:
    reward_model.config.pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id


gen_kwargs = dict(
    max_new_tokens=64,
    do_sample=True,
    top_p=0.9,
    temperature=0.7,
    pad_token_id=tokenizer.eos_token_id,
)

# ---- STOP AT </answer> ----
class StopOnSubsequence(StoppingCriteria):
    def __init__(self, stop_ids):
        super().__init__()
        self.stop_ids = stop_ids

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        if input_ids.shape[1] < len(self.stop_ids):
            return False
        tail = input_ids[0, -len(self.stop_ids):].tolist()
        return tail == self.stop_ids

STOP_IDS = tokenizer.encode("</answer>", add_special_tokens=False)
STOPPING = StoppingCriteriaList([StopOnSubsequence(STOP_IDS)])


# >>> ADDED: decision tail to make the task “judge the think”, not continue it
DECISION_TAIL = (
    "\n\n"
    "Decide if the provided <think> will lead to the correct final answer for the <question>.\n"
    "Reply in EXACTLY this format (no extra text): "
    "<answer>1 if the provided <think> will lead to the correct final answer for the <question>  else 0</answer>\n"
    "Do NOT continue solving; only judge."
)

# >>> ADDED: helper to truncate the <think> content to the first N tokens
def truncate_think_tokens(query_text: str, tokenizer, n: int = 60) -> str:
    m = re.search(r"<think>(.*?)</think>", query_text, flags=re.DOTALL | re.IGNORECASE)
    if not m:
        return query_text
    think_text = m.group(1)
    ids = tokenizer.encode(think_text, add_special_tokens=False)
    ids = ids[:n]
    think_trunc = tokenizer.decode(ids, skip_special_tokens=True)
    start, end = m.span(1)
    return query_text[:start] + think_trunc + query_text[end:]

# >>> ADDED: re-tokenize WITH the decision tail AND with <think> truncated to 60 tokens
def _retok_with_tail(ex):
    # keep the original for inspection if needed
    q_trunc = truncate_think_tokens(ex["query"], tokenizer, n=60)   # <<< truncate <think> here
    q_with_tail = q_trunc + DECISION_TAIL
    enc = tokenizer(
        q_with_tail,
        add_special_tokens=True,
        truncation=True,
        max_length=2048,
        padding=False,
        return_attention_mask=True,
    )
    return {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "query": q_with_tail,                 # overwrite to the tailed version for clarity
        "target_label": int(ex["target_label"]),
    }

# switch to python mode to safely map
ppo_ds = ppo_ds.with_format("python")
ppo_ds = ppo_ds.map(_retok_with_tail, desc="Appending decision tail")
ppo_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "target_label"])


# --- REPLACE your RegexRewardModel with this TRL-compatible shim ---



os.environ["WANDB_DISABLED"] = "true"

ppo_args_dict = {
    "per_device_train_batch_size": 8,
    "per_device_eval_batch_size": 8,
    "gradient_accumulation_steps": 1,
    "num_train_epochs": 3,
    "response_length": 128,
    "temperature": gen_kwargs["temperature"],
    "kl_estimator": "k3",
    "kl_coef": 0.02,
    "whiten_rewards": False,
    "num_ppo_epochs": 1,
    "num_mini_batches": 8,
}
ppo_config = PPOConfig(**ppo_args_dict)

ppo_trainer = PPOTrainer(
    args=ppo_config,
    processing_class=tokenizer,
    model=policy,
    ref_model=ref_policy,
    reward_model=reward_model,
    value_model=value_model,
    train_dataset=ppo_ds,
    eval_dataset=ppo_ds,
    data_collator=None
)

print("PPOTrainer created:", ppo_trainer)

# Patch PPOTrainer.generate so every internal call uses our stopping criteria
# Ensure all generations during PPO stop at </answer>
# Ensure all generations during PPO stop at </answer> even with TRL wrappers/accelerate

# 1) find the real policy with a .generate method inside the PolicyAndValueWrapper
def _find_generate_target(ppo_trainer):
    wrapper = ppo_trainer.model
    # try the common attribute names first
    candidates = [
        getattr(wrapper, "policy_model", None),
        getattr(wrapper, "actor_model", None),
        getattr(wrapper, "policy", None),
        getattr(wrapper, "model", None),
        getattr(wrapper, "pretrained_model", None),
    ]
    # also try unwrapping accelerate/DDP modules
    expanded = []
    for c in candidates:
        if c is None:
            continue
        expanded.append(c)
        if hasattr(c, "module"):
            expanded.append(c.module)
    # return the first thing that has a callable .generate
    for m in expanded:
        if hasattr(m, "generate") and callable(getattr(m, "generate")):
            return m
    raise AttributeError("Could not locate a policy model with .generate inside PPOTrainer.model")

_policy_gen_target = _find_generate_target(ppo_trainer)

# 2) monkey-patch its .generate to always include our stopping criteria
_orig_generate = _policy_gen_target.generate

def _generate_with_stop(*args, **kwargs):
    if "stopping_criteria" in kwargs and kwargs["stopping_criteria"] is not None:
        sc = kwargs["stopping_criteria"]
        # make sure our STOPPING is appended (handles both list and StoppingCriteriaList)
        merged = list(sc) + list(STOPPING)
        kwargs["stopping_criteria"] = StoppingCriteriaList(merged)
    else:
        kwargs["stopping_criteria"] = STOPPING
    return _orig_generate(*args, **kwargs)

_policy_gen_target.generate = _generate_with_stop

ppo_trainer.train()


pdb.set_trace()
