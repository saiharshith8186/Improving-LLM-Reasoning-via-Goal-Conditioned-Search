# hf_rollout.py
import time
import re
from typing import Dict, Any
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# === New: configure the final-answer tag ===
FINAL_TAG = "####"

def format_prompt(user_question: str) -> str:
    # Ask the model to end with a single line starting with "#### "
    return (
        f"Please think step-by-step and clearly show your reasoning.\n"
        f"At the very end, write the final numeric or short answer on a new line that begins with '{FINAL_TAG} '.\n"
        f"Example of the last line format: {FINAL_TAG} 42\n\n"
        f"Question: {user_question}\n"
        f"Answer:\n"
    )

def _rough_token_count(s: str) -> int:
    return max(1, len(s) // 4)

def _has_final_line(text: str) -> bool:
    # Detect a line that starts with #### followed by some non-space
    return re.search(rf"(?m)^{re.escape(FINAL_TAG)}\s*\S+", text) is not None

class HFBaseGenerator:
    def __init__(
        self,
        model_name: str = "meta-llama/Llama-3.2-3B-Instruct",
        dtype: torch.dtype | None = None,
        device_map: str = "cpu",
    ):
        self.tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

        if dtype is None:
            dtype = torch.float32 if device_map == "cpu" or not torch.cuda.is_available() else torch.float16

        print(f"[HF] Loading base: {model_name} (device_map={device_map}, dtype={dtype})")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=dtype,
            device_map=device_map,
        )
        self.model.eval()
        print("[HF] Base model loaded.")

    @torch.inference_mode()
    def generate_once(
        self,
        formatted_prompt: str,
        target_tokens: int = 124,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ) -> Dict[str, Any]:
        inputs = self.tok(formatted_prompt, return_tensors="pt").to(self.model.device)
        start = time.time()
        out = self.model.generate(
            **inputs,
            max_new_tokens=target_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=self.tok.eos_token_id,
        )
        full = self.tok.decode(out[0], skip_special_tokens=True)
        text = full[len(formatted_prompt):] if full.startswith(formatted_prompt) else full
        return {
            "text": text,
            "actual_tokens": _rough_token_count(text),
            "generation_time": time.time() - start,
            "is_complete": _has_final_line(text),   # <<< changed
        }

    @torch.inference_mode()
    def continue_from(
        self,
        base_prompt: str,
        partial_text: str,
        extra_tokens: int = 124,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ) -> Dict[str, Any]:
        new_prompt = base_prompt + partial_text
        inputs = self.tok(new_prompt, return_tensors="pt").to(self.model.device)
        start = time.time()
        out = self.model.generate(
            **inputs,
            max_new_tokens=extra_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=self.tok.eos_token_id,
        )
        full = self.tok.decode(out[0], skip_special_tokens=True)
        delta = full[len(new_prompt):] if full.startswith(new_prompt) else full
        new_text = partial_text + delta
        return {
            "text": new_text,
            "delta": delta,
            "actual_tokens": _rough_token_count(delta),
            "generation_time": time.time() - start,
            "is_complete": _has_final_line(new_text),  # <<< changed
        }


