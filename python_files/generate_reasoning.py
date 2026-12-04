# import json
# import re
# from datasets import load_dataset
# from transformers import AutoTokenizer, AutoModelForCausalLM
# import torch
# from tqdm import tqdm
# from typing import Tuple, List

# # ---- CONFIG ----
# MODEL_NAME = "Qwen/Qwen3-0.6B-Base"   # change if desired
# NUM_EXAMPLES = 20                                   # how many GSM8K questions to process
# MAX_NEW_TOKENS = 256
# NUM_TRACES = 3                                      # <-- generate 3 reasoning traces per question
# TEMPERATURE = 0.7                                   # sampling temperature (>0 to get different traces)
# TOP_P = 0.95                                        # nucleus sampling
# OUTPUT_JSON = "gsm8k_cot_multi.json"
# OUTPUT_TEXT = "gsm8k_cot_multi.txt"
# DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# # ---- Load model + tokenizer ----
# print(f"Loading {MODEL_NAME} ...")
# tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
# model = AutoModelForCausalLM.from_pretrained(
#     MODEL_NAME,
#     torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
#     device_map="auto"
# )

# # ---- Load GSM8K dataset ----
# gsm8k = load_dataset("openai/gsm8k", "main", split="test")
# print(f"Loaded GSM8K test set with {len(gsm8k)} examples.")

# # ---- Helpers ----
# def split_cot_and_answer(text: str) -> Tuple[str, str]:
#     """
#     Split the generated text into chain-of-thought (cot) and final_answer.
#     Looks for 'Final Answer:' or 'Answer:' (case-insensitive). If not found,
#     heuristically extracts the last line as final answer.
#     """
#     # Normalize whitespace
#     text = text.strip()
#     # Try explicit marker first
#     m = re.search(r"(?:Final Answer|Answer)[:\s]*(.*)", text, re.IGNORECASE | re.DOTALL)
#     if m:
#         before = text[:m.start()].strip()
#         answer = m.group(1).strip()
#         # answer may include extra text after newline; take first line
#         answer = answer.splitlines()[0].strip()
#         return before, answer
#     # fallback: split by last newline (common pattern) and treat last line as final answer
#     if "\n" in text:
#         *rest, last = text.splitlines()
#         cot = "\n".join(rest).strip()
#         final = last.strip()
#         # if last line looks like non-answer (too long), fallback to full text as cot
#         if len(final.split()) > 15:  # heuristic: if last line is long, assume no clear final answer
#             return text, ""
#         return cot, final
#     # no newline — return whole text as cot, empty final
#     return text, ""

# def clean_generated(full_text: str, prompt: str) -> str:
#     """Remove the prompt prefix from the generated sequence if present."""
#     # Model often returns the full prompt + generated — remove prompt
#     if full_text.startswith(prompt):
#         return full_text[len(prompt):].strip()
#     # Sometimes tokenization introduces subtle differences; try a safer approach:
#     # find first occurrence of a substring of the prompt's last ~40 chars
#     tail = prompt[-120:]
#     idx = full_text.find(tail)
#     if idx != -1:
#         return full_text[idx + len(tail):].strip()
#     return full_text.strip()

# # ---- Inference loop ----
# results = []
# with open(OUTPUT_TEXT, "w", encoding="utf-8") as txt_f:
#     for i, sample in enumerate(tqdm(gsm8k.select(range(NUM_EXAMPLES)))):
#         question = sample["question"].strip()
#         gold = sample.get("answer", "").strip()

#         prompt = f"""Question: {question}

# Let's think step by step to solve this problem carefully.
# Show the chain-of-thought (detailed reasoning), then give the final numeric answer labeled "Final Answer:" on its own line.
# """

#         # prepare inputs
#         inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

#         # generate NUM_TRACES different outputs using sampling
#         with torch.no_grad():
#             outputs = model.generate(
#                 **inputs,
#                 max_new_tokens=MAX_NEW_TOKENS,
#                 do_sample=True,
#                 temperature=TEMPERATURE,
#                 top_p=TOP_P,
#                 num_return_sequences=NUM_TRACES,
#                 pad_token_id=tokenizer.eos_token_id
#             )

#         # outputs: tensor (num_return_sequences, seq_len) if num_return_sequences>1
#         # decode each
#         cot_traces: List[str] = []
#         final_answers: List[str] = []
#         decoded_texts = [tokenizer.decode(seq, skip_special_tokens=True) for seq in outputs]

#         for gen_text in decoded_texts:
#             # remove prompt prefix if present
#             gen = clean_generated(gen_text, prompt)
#             cot, final = split_cot_and_answer(gen)
#             cot_traces.append(cot)
#             final_answers.append(final)

#         # store structured result
#         results.append({
#             "question": question,
#             "gold_answer": gold,
#             "cot_traces": cot_traces,
#             "final_answers": final_answers
#         })

#         # write human-readable block to text file
#         txt_f.write("="*80 + "\n")
#         txt_f.write(f"Example {i+1}\n")
#         txt_f.write(f"Question: {question}\n")
#         if gold:
#             txt_f.write(f"Gold Answer: {gold}\n")
#         txt_f.write("\n")
#         for t_idx, (cot_text, final_ans) in enumerate(zip(cot_traces, final_answers), start=1):
#             txt_f.write(f"--- Trace {t_idx} ---\n")
#             txt_f.write("Chain-of-thought:\n")
#             txt_f.write(cot_text.strip() + "\n\n")
#             txt_f.write(f"Final Answer: {final_ans}\n\n")
#         txt_f.write("\n")

# # ---- Save JSON ----
# with open(OUTPUT_JSON, "w", encoding="utf-8") as jf:
#     json.dump(results, jf, indent=2, ensure_ascii=False)

# print(f"\n✅ Wrote {len(results)} questions to:\n - JSON: {OUTPUT_JSON}\n - Text: {OUTPUT_TEXT}")


import json
import re
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from tqdm import tqdm
from typing import Tuple, List, Optional
from fractions import Fraction

# ---- CONFIG ----
MODEL_NAME = "Qwen/Qwen3-0.6B-Base"   # change if desired
NUM_EXAMPLES = 20                                   # how many GSM8K questions to process
MAX_NEW_TOKENS = 256
NUM_TRACES = 3                                      # <-- generate 3 reasoning traces per question
TEMPERATURE = 0.7                                   # sampling temperature (>0 to get different traces)
TOP_P = 0.95                                        # nucleus sampling
OUTPUT_JSON = "gsm8k_cot_multi.json"
OUTPUT_TEXT = "gsm8k_cot_multi.txt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---- Load model + tokenizer ----
print(f"Loading {MODEL_NAME} ...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto"
)

# ---- Load GSM8K dataset ----
gsm8k = load_dataset("openai/gsm8k", "main", split="test")
print(f"Loaded GSM8K test set with {len(gsm8k)} examples.")

# ---- Helpers: parsing & splitting ----
def parse_numeric(s: str) -> Optional[float]:
    """
    Try to parse a numeric value from string s.
    Supports:
      - mixed numbers like '1 1/2'
      - simple fractions like '3/4'
      - integers and decimals like '-12', '3.14'
    Returns float on success, or None if no parseable numeric found.
    """
    if s is None:
        return None
    orig = s
    s = s.strip()
    # remove commas in numbers like 1,000
    s = s.replace(",", "")
    # look for mixed number: e.g. "2 1/2"
    m = re.search(r'([+-]?\d+)\s+(\d+)\s*/\s*(\d+)', s)
    if m:
        whole = int(m.group(1))
        num = int(m.group(2))
        den = int(m.group(3))
        try:
            return whole + Fraction(num, den)
        except Exception:
            pass
    # fraction like "3/4" possibly with sign
    m = re.search(r'([+-]?\d+)\s*/\s*(\d+)', s)
    if m:
        num = int(m.group(1))
        den = int(m.group(2))
        if den == 0:
            return None
        return Fraction(num, den)
    # decimal / integer
    m = re.search(r'([+-]?\d+(?:\.\d+)?)', s)
    if m:
        try:
            return float(m.group(1))
        except Exception:
            try:
                return float(Fraction(m.group(1)))
            except Exception:
                return None
    return None

def split_cot_and_answer(text: str) -> Tuple[str, str]:
    """
    Split the generated text into chain-of-thought (cot) and final_answer.
    Looks for 'Final Answer:' or 'Answer:' (case-insensitive). If not found,
    heuristically extracts the last line as final answer.
    """
    if not text:
        return "", ""
    text = text.strip()
    # Try explicit marker first
    m = re.search(r"(?:Final Answer|Answer)[:\s]*(.*)", text, re.IGNORECASE | re.DOTALL)
    if m:
        before = text[:m.start()].strip()
        answer = m.group(1).strip()
        answer = answer.splitlines()[0].strip()
        return before, answer
    # Fallback: treat last non-empty line as final answer
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() != ""]
    if len(lines) == 0:
        return text, ""
    if len(lines) == 1:
        return "", lines[0]
    # multiple lines: last line likely final
    cot = "\n".join(lines[:-1]).strip()
    final = lines[-1].strip()
    # If the last line is long (likely not just final answer), prefer to return empty final
    if len(final.split()) > 15:
        return text, ""
    return cot, final

def clean_generated(full_text: str, prompt: str) -> str:
    """Remove the prompt prefix from the generated sequence if present."""
    if not full_text:
        return ""
    if full_text.startswith(prompt):
        return full_text[len(prompt):].strip()
    # Try weaker match using tail of the prompt
    tail = prompt[-120:]
    idx = full_text.find(tail)
    if idx != -1:
        return full_text[idx + len(tail):].strip()
    return full_text.strip()

def answers_equal(a: Optional[float], b: Optional[float], tol=1e-6) -> bool:
    """
    Compare two parsed numeric answers.
    Accepts Fractions or floats from parse_numeric.
    """
    if a is None or b is None:
        return False
    try:
        # Convert to float for comparison (Fraction supports float())
        return abs(float(a) - float(b)) <= tol
    except Exception:
        return False

# ---- Inference loop ----
results = []
with open(OUTPUT_TEXT, "w", encoding="utf-8") as txt_f:
    for i, sample in enumerate(tqdm(gsm8k.select(range(NUM_EXAMPLES)))):
        question = sample["question"].strip()
        gold_raw = sample.get("answer", "").strip()

        prompt = f"""Question: {question}

Let's think step by step to solve this problem carefully.
Show the chain-of-thought (detailed reasoning), then give the final numeric answer labeled "Final Answer:" on its own line.
"""

        # prepare inputs
        inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

        # generate NUM_TRACES different outputs using sampling
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                num_return_sequences=NUM_TRACES,
                pad_token_id=tokenizer.eos_token_id
            )

        # decode each
        decoded_texts = [tokenizer.decode(seq, skip_special_tokens=True) for seq in outputs]

        cot_traces: List[str] = []
        final_answers: List[str] = []
        trace_parsed: List[Optional[float]] = []
        trace_correct: List[bool] = []

        # parse gold numeric once
        gold_parsed = parse_numeric(gold_raw)

        for gen_text in decoded_texts:
            gen = clean_generated(gen_text, prompt)
            cot, final = split_cot_and_answer(gen)
            parsed = parse_numeric(final)
            is_correct = False
            if gold_parsed is not None and parsed is not None:
                # numeric compare with tolerance
                is_correct = answers_equal(parsed, gold_parsed, tol=1e-6)
            else:
                # fallback: string normalization comparison (very loose)
                if final != "" and gold_raw != "":
                    def norm(s):
                        return re.sub(r'\s+', ' ', s.strip().lower())
                    is_correct = norm(final) in norm(gold_raw) or norm(gold_raw) in norm(final)

            cot_traces.append(cot)
            final_answers.append(final)
            trace_parsed.append(parsed)
            trace_correct.append(bool(is_correct))

        any_correct = any(trace_correct)

        # store structured result
        results.append({
            "question": question,
            "gold_answer_raw": gold_raw,
            "gold_answer_parsed": float(gold_parsed) if gold_parsed is not None else None,
            "cot_traces": cot_traces,
            "final_answers": final_answers,
            "trace_parsed_answers": [float(x) if x is not None else None for x in trace_parsed],
            "trace_correct": trace_correct,
            "any_correct": any_correct
        })

        # write human-readable block to text file
        txt_f.write("="*80 + "\n")
        txt_f.write(f"Example {i+1}\n")
        txt_f.write(f"Question: {question}\n")
        if gold_raw:
            txt_f.write(f"Gold Answer (raw): {gold_raw}\n")
            txt_f.write(f"Gold Answer (parsed): {float(gold_parsed) if gold_parsed is not None else 'N/A'}\n")
        txt_f.write("\n")
        for t_idx, (cot_text, final_ans, parsed_val, corr) in enumerate(
                zip(cot_traces, final_answers, trace_parsed, trace_correct), start=1):
            txt_f.write(f"--- Trace {t_idx} ---\n")
            txt_f.write("Chain-of-thought:\n")
            txt_f.write((cot_text.strip() + "\n\n") if cot_text else " (no cot captured) \n\n")
            txt_f.write(f"Final Answer (raw): {final_ans}\n")
            txt_f.write(f"Final Answer (parsed): {float(parsed_val) if parsed_val is not None else 'N/A'}\n")
            txt_f.write(f"Correct: {'YES' if corr else 'NO'}\n\n")
        txt_f.write(f"Any trace correct: {'YES' if any_correct else 'NO'}\n\n")

# ---- Save JSON ----
with open(OUTPUT_JSON, "w", encoding="utf-8") as jf:
    json.dump(results, jf, indent=2, ensure_ascii=False)

print(f"\n Wrote {len(results)} questions to:\n - JSON: {OUTPUT_JSON}\n - Text: {OUTPUT_TEXT}")
