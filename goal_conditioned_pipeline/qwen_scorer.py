# qwen_scorer.py
import os
import json
import pathlib
import torch
from typing import Tuple, List
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

YES_STRINGS = ["yes", "Yes", "YES"]
NO_STRINGS  = ["no", "No", "NO"]

def _first_token_ids(tok, words: List[str]) -> List[int]:
    ids = set()
    for w in words:
        enc = tok(w, add_special_tokens=False).input_ids
        if enc:
            ids.add(enc[0])
    return list(ids)

class QwenYesNoScorer:
    """
    Loads your fine-tuned Qwen controller (0.5B base + LoRA adapter) and
    computes P(yes), P(no) by reading the first generated-token logits.
    """
    def __init__(
        self,
        base_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        adapter_dir: str = "qwen_weights",          # relative OK; we'll resolve to absolute
        dtype: torch.dtype = torch.float32,         # CPU-friendly
        device_map: str = "auto",                    # force CPU here
    ):
        # base model
        self.tok = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            trust_remote_code=True,
            torch_dtype=dtype,
            device_map=device_map,
        )

        # ---- force absolute local path & sanity-check
        adapter_dir = str(pathlib.Path(adapter_dir).resolve())
        print(f"[QWEN SCORER] Loading LoRA from: {adapter_dir}")
        assert os.path.isdir(adapter_dir), f"Adapter dir not found: {adapter_dir}"
        assert os.path.exists(os.path.join(adapter_dir, "adapter_config.json")), \
            f"Missing adapter_config.json in {adapter_dir}"

        # apply tokens/template if present
        self._maybe_apply_adapter_tokens_and_template(adapter_dir)

        # ---- load LoRA from local folder (avoid HF repo lookup)
        self.model = PeftModel.from_pretrained(self.model, adapter_dir)
        self.model.eval()

        self.yes_ids = _first_token_ids(self.tok, YES_STRINGS)
        self.no_ids  = _first_token_ids(self.tok, NO_STRINGS)

    def _maybe_apply_adapter_tokens_and_template(self, adapter_dir: str):
        p = pathlib.Path(adapter_dir)

        add_path = p / "added_tokens.json"
        if add_path.exists():
            with open(add_path, "r", encoding="utf-8") as f:
                token_map = json.load(f)  # token -> id (ids not required)
            new_tokens = [t for t in token_map.keys() if t not in self.tok.get_vocab()]
            if new_tokens:
                self.tok.add_tokens(new_tokens)
                self.model.resize_token_embeddings(len(self.tok))

        tmpl_path = p / "chat_template.jinja"
        if tmpl_path.exists():
            self.tok.chat_template = tmpl_path.read_text(encoding="utf-8")

    def _build_prompt(self, question: str, partial: str) -> str:
        content = (
            "You are a verifier. Given a math question and a partial solution, "
            "decide if this partial path will lead to a correct final answer.\n\n"
            f"Question:\n{question}\n\n"
            f"Partial reasoning so far:\n{partial}\n\n"
            "Answer ONLY 'yes' or 'no'."
        )
        messages = [
            {"role": "system", "content": "You are a helpful, precise verifier."},
            {"role": "user", "content": content},
        ]
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    @torch.inference_mode()
    def yes_no_prob(self, question: str, partial_reasoning: str) -> Tuple[float, float]:
        prompt = self._build_prompt(question, partial_reasoning)
        inputs = self.tok(prompt, return_tensors="pt").to(self.model.device)

        out = self.model.generate(
            **inputs,
            max_new_tokens=1,                  # only need first step
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )
        logits0 = out.scores[0][0]             # [vocab]
        probs = torch.softmax(logits0, dim=-1)

        p_yes = float(probs[self.yes_ids].sum().clamp(0, 1).item()) if self.yes_ids else 0.0
        p_no  = float(probs[self.no_ids].sum().clamp(0, 1).item())  if self.no_ids  else 0.0

        z = p_yes + p_no
        if z > 0:
            p_yes, p_no = p_yes / z, p_no / z
        else:
            p_yes, p_no = 0.5, 0.5
        return p_yes, p_no
