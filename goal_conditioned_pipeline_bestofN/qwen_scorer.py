# qwen_scorer.py
import os
import json
import pathlib
import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

def _strict_label_from_text(s: str) -> str:
    """
    Robust but strict: look only at the very start, ignore punctuation/whitespace.
    """
    s = (s or "")
    head = re.sub(r"[^A-Za-z]", "", s[:10]).lower()  # normalize first ~10 chars
    if head.startswith("yes"):
        return "yes"
    if head.startswith("no"):
        return "no"
    return "no"

class QwenYesNoScorer:
    """
    Loads Qwen 0.5B + LoRA and returns a strict yes/no by generating 1–2 short tokens.
    """
    def __init__(
        self,
        base_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        adapter_dir: str = "qwen_weights",
        dtype: torch.dtype | None = None,
        device_map: str = "cpu",
    ):
        if dtype is None:
            dtype = torch.float32

        self.tok = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            trust_remote_code=True,
            torch_dtype=dtype,
            device_map=device_map,
        )

        adapter_dir = str(pathlib.Path(adapter_dir).resolve())
        print(f"[QWEN SCORER] Loading LoRA from: {adapter_dir}")
        assert os.path.isdir(adapter_dir), f"Adapter dir not found: {adapter_dir}"
        assert os.path.exists(os.path.join(adapter_dir, "adapter_config.json")), \
            f"Missing adapter_config.json in {adapter_dir}"

        self._maybe_apply_adapter_tokens_and_template(adapter_dir)
        self.model = PeftModel.from_pretrained(self.model, adapter_dir)
        self.model.eval()

    def _maybe_apply_adapter_tokens_and_template(self, adapter_dir: str):
        p = pathlib.Path(adapter_dir)
        add_path = p / "added_tokens.json"
        if add_path.exists():
            with open(add_path, "r", encoding="utf-8") as f:
                token_map = json.load(f)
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
            f"Question:\n{question}\n\nPartial reasoning so far:\n{partial}\n\n"
            "Reply with exactly one word: yes or no."
        )
        messages = [
            {"role": "system", "content": "You are a helpful, precise verifier."},
            {"role": "user", "content": content},
        ]
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    @torch.inference_mode()
    def yes_no_label(
        self,
        question: str,
        partial_reasoning: str,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        prompt = self._build_prompt(question, partial_reasoning)
        inputs = self.tok(prompt, return_tensors="pt").to(self.model.device)
        out_ids = self.model.generate(
            **inputs,
            max_new_tokens=2,       # short, reduces rambling
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=self.tok.eos_token_id,
            # no 'generator' kwarg (avoids PEFT incompat issues)
        )[0]
        out_text = self.tok.decode(out_ids[len(inputs.input_ids[0]):], skip_special_tokens=True)
        return _strict_label_from_text(out_text)


