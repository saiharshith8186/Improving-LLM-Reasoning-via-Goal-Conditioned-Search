# from trl import SFTTrainer
# from datasets import load_dataset

# trainer = SFTTrainer(
#     model="Qwen/Qwen3-0.6B",
#     train_dataset=load_dataset("trl-lib/Capybara", split="train"),
# )
# trainer.train()


from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig, get_peft_model
import torch
import os

# =========== base =============
MODEL_NAME = "Qwen/Qwen3-0.6B-Base"   # replace with the exact hub id you have
# DATASET_ID = "VGS-AI/OpenR1-VM"
DATASET_ID = "gsm8k"
OUTPUT_DIR = "./qwen3_openr1vm_lora"
USE_LORA = True
FILTER_REWARD_TRUE = True   # keep only traces where reward == True
MAX_LENGTH = 2048
BATCH_SIZE = 4
NUM_EPOCHS = 3
LEARNING_RATE = 2e-5
# ========================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading dataset:", DATASET_ID)
# ds = load_dataset(DATASET_ID, split="train")  # dataset has single 'train' split
ds = load_dataset(DATASET_ID, "main",split="train")  # dataset has single 'train' split
ds = ds.select(range(10))
print("Dataset length:", len(ds))
print("Example columns:", ds.column_names)

# Optional filtering: only keep successful traces if dataset uses 'reward' boolean
if FILTER_REWARD_TRUE and "reward" in ds.column_names:
    # reward may be bool or 0/1
    ds = ds.filter(lambda ex: bool(ex.get("reward", False)))
    print("After filtering reward==True, length:", len(ds))

# Build prompt/response mapping
def build_prompt(example):
    # Use 'problem' as instruction and 'solution' as the model output (CoT + answer)
    problem = example.get("problem", "").strip()
    solution = example.get("solution", "").strip()
    # fallback: if solution empty, use processed_answer or answer
    if not solution:
        solution = example.get("processed_answer", "").strip() or example.get("answer", "").strip()

    # simple instruction format for SFT
    prompt = f"### Instruction:\n{problem}\n\n### Response:\n"
    return {"prompt_text": prompt, "response_text": solution}

ds = ds.map(build_prompt, remove_columns=ds.column_names)

# Load tokenizer
print("Loading tokenizer:", MODEL_NAME)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Tokenization + label construction: mask prompt tokens with -100
def tokenize_fn(example):
    prompt = example["prompt_text"]
    response = example["response_text"]
    full = prompt + response
    tok_full = tokenizer(full, truncation=True, max_length=MAX_LENGTH, padding=False)
    tok_prompt = tokenizer(prompt, truncation=True, max_length=MAX_LENGTH, padding=False)
    input_ids = tok_full["input_ids"]
    # create labels where prompt tokens are -100 to only train on response
    labels = [-100] * len(tok_prompt["input_ids"]) + tok_full["input_ids"][len(tok_prompt["input_ids"]):]
    attention_mask = tok_full.get("attention_mask", [1] * len(input_ids))
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}

ds_tok = ds.map(tokenize_fn, batched=False, remove_columns=ds.column_names)
# Make sure dataset is in memory-friendly form
ds_tok.set_format(type="torch", columns=["input_ids", "labels", "attention_mask"])

# ===== Load model (LoRA/PEFT) =====
if USE_LORA:
    print("Loading base model (for LoRA).")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, trust_remote_code=True, device_map="auto")
    # Configure LoRA
    lora_config = LoraConfig(
        r=8,
        lora_alpha=32,
        target_modules=["query_key_value", "dense", "w1", "w2"],  # model-specific; usually safe defaults
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
else:
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, trust_remote_code=True, device_map="auto")




sft_config = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=8,
    learning_rate=LEARNING_RATE,
    fp16=True,
)

trainer = SFTTrainer(
    model=model,
    train_dataset=ds_tok,
    args=sft_config,
    processing_class=tokenizer,
)


# Train
trainer.train()

# Save adapter or full model
if USE_LORA:
    print("Saving LoRA adapter to:", os.path.join(OUTPUT_DIR, "lora_adapter"))
    model.save_pretrained(os.path.join(OUTPUT_DIR, "lora_adapter"))
else:
    trainer.save_model(os.path.join(OUTPUT_DIR, "full_model"))

print("Done.")
