import time, torch
from typing import Dict, Any
from transformers import AutoTokenizer, AutoModelForCausalLM

def format_prompt(user_question: str) -> str:
    return f"Please think step-by-step and put your final answer within \\boxed{{}}.\n\nQuestion: {user_question}\nAnswer:"

def _rough_token_count(s: str) -> int:
    return max(1, len(s)//4)

class HFBaseGenerator:
    def __init__(self,
                 model_name="meta-llama/Llama-3.2-3B-Instruct",  # <- default to Llama-2 7B chat
                 dtype=torch.float32,                         # CPU-friendly; use bfloat16/float16 on GPU
                 device_map="auto"):
        self.tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tok.pad_token is None:                       # Llama often lacks a pad token
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=dtype,
            device_map=device_map,
            low_cpu_mem_usage=True,
        )
        self.model.eval()


    @torch.inference_mode()
    def generate_once(self, formatted_prompt, target_tokens=124,
                      temperature=0.7, top_p=0.95) -> Dict[str, Any]:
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
        text = self.tok.decode(out[0], skip_special_tokens=True)
        if text.startswith(formatted_prompt):
            text = text[len(formatted_prompt):]
        return {
            "text": text,
            "actual_tokens": _rough_token_count(text),
            "generation_time": time.time() - start,
            "is_complete": "\\boxed{" in text,
        }

    @torch.inference_mode()
    def continue_from(self, base_prompt, partial_text, extra_tokens=124,
                      temperature=0.7, top_p=0.95):
        new_prompt = base_prompt + partial_text
        inputs = self.tok(new_prompt, return_tensors="pt").to(self.model.device)
        out = self.model.generate(
            **inputs,
            max_new_tokens=extra_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=self.tok.eos_token_id,
        )
        new_text = self.tok.decode(out[0], skip_special_tokens=True)
        delta = new_text[len(new_prompt):] if new_text.startswith(new_prompt) else new_text
        return {"text": partial_text + delta, "delta": delta, "is_complete": "\\boxed{" in new_text}
