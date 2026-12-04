import re
import math
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def seqs_for(word: str):
        variants = [word, " " + word, word.capitalize(), " " + word.capitalize()]
        seqs = []
        for v in variants:
            ids = tok(v, add_special_tokens=False).input_ids
            if ids:
                seqs.append(ids)
        # longest-first helps match multi-token tails reliably
        return sorted(seqs, key=len, reverse=True)

def match_tail(ids, tails):
        for t in tails:
            if len(ids) >= len(t) and ids[-len(t):] == t:
                return t
        return None

def first_token_ids_for(word: str):
        ids = []
        for seq in seqs_for(word):
            ids.append(seq[0])
        # de-dup
        seen, out = set(), []
        for i in ids:
            if i not in seen:
                seen.add(i)
                out.append(i)
        return out


def bottle_neck_prob(ques,partial_op,model_name):
    if not hasattr(bottle_neck_prob, "_cache"):
        bottle_neck_prob._cache = {}
    cache = bottle_neck_prob._cache
    if model_name not in cache:
        tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype="auto", device_map="auto", trust_remote_code=True
        ).eval()
        cache[model_name] = (tok, model)
    else:
        tok, model = cache[model_name]

    # ---- build a prompt that forces: (reasoning) then a final line "yes" or "no"
    messages = [
        {
            "role": "system",
            "content": (
                "You are a verifier. Briefly think step by step about whether the partial output "
                "will lead to the correct final answer. On the LAST line, output exactly 'yes' or 'no' "
                "(lowercase), and nothing after."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question / context:\n{ques}\n\n"
                f"Partial output:\n{partial_op}\n\n"
                "Will this partial output lead to the correct final answer?\n"
                "Reason first, then end with a single line: yes or no."
            ),
        },
    ]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # ---- generate full reasoning + final yes/no; keep per-step scores
    enc = tok(prompt, return_tensors="pt")
    enc = {k: v.to(model.device) for k, v in enc.items()}
    gen = model.generate(
        **enc,
        max_new_tokens=256,
        do_sample=False,                 # deterministic; change to True if you want sampling
        return_dict_in_generate=True,
        output_scores=True,
        pad_token_id=tok.eos_token_id,
        eos_token_id=tok.eos_token_id,
    )

    # New tokens and their per-step logits
    new_ids = gen.sequences[0][enc["input_ids"].shape[1]:].tolist()
    scores = list(gen.scores)

    # strip trailing EOS from alignment, if any
    if tok.eos_token_id is not None and new_ids and new_ids[-1] == tok.eos_token_id:
        new_ids = new_ids[:-1]
        scores = scores[:-1]

    yes_seqs = seqs_for("yes")
    no_seqs  = seqs_for("no")


    tail = match_tail(new_ids, yes_seqs) or match_tail(new_ids, no_seqs)
    if tail is None:
        # Fallback: try regex on text; if still not found, use last step as best-effort
        text = tok.decode(new_ids, skip_special_tokens=True)
        m = re.search(r"(yes|no)\s*$", text, flags=re.IGNORECASE)
        if m:
            # rebuild tokenization of the matched piece and retry alignment
            tail_try = tok(" " + m.group(1).lower(), add_special_tokens=False).input_ids
            if len(new_ids) >= len(tail_try) and new_ids[-len(tail_try):] == tail_try:
                tail = tail_try
        if tail is None:
            # best-effort: use last step for probability readout
            decision_step_idx = max(len(scores) - 1, 0)
        else:
            decision_step_idx = len(new_ids) - len(tail)
    else:
        decision_step_idx = len(new_ids) - len(tail)

    # ---- probability distribution at the decision step (first token of yes/no)
    logits = scores[decision_step_idx]          # [1, vocab]
    probs = torch.softmax(logits, dim=-1)[0]    # [vocab]

    yes_first_ids = first_token_ids_for("yes")
    yes_prob = float(probs[yes_first_ids].sum()) if yes_first_ids else 0.0

    no_first_ids = first_token_ids_for("no")
    no_prob = float(probs[no_first_ids].sum()) if no_first_ids else 0.0

    return yes_prob,no_prob
