



import time, torch
from typing import Dict, Any
from transformers import AutoTokenizer, AutoModelForCausalLM

def format_prompt(user_question: str) -> str:
    """Format prompt with #### as the final answer marker."""
    return f"Please think step-by-step and put your final answer after ####.\n\nQuestion: {user_question}\nAnswer:"

def _rough_token_count(s: str) -> int:
    return max(1, len(s)//4)

def is_complete_solution(text: str) -> bool:
    """
    Check if text contains a complete solution with #### marker.
    
    """
    if "####" not in text:
        return False
    
    # Split by #### and check what comes after
    parts = text.split("####")
    if len(parts) < 2:
        return False
    
    # Get content after the last ####
    after_hash = parts[-1].strip()
    
    # Must have meaningful content after #### (at least 2 chars)
    # Like "72" or "5" or "x=3"
    if len(after_hash) < 2:
        return False
    
    # Also check that #### appears in the last 30% of text
    # (to avoid false positives where #### is mentioned early)
    last_hash_pos = text.rfind("####")
    text_length = len(text)
    
    # If #### is too early in the text, probably not final answer
    if last_hash_pos < (text_length * 0.6):
        return False
    
    return True


class HFBaseGenerator:
    def __init__(self,
                 model_name="meta-llama/Llama-3.2-3B-Instruct",
                 dtype=torch.float32,
                 device_map="auto"):
        self.tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            dtype=dtype,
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
            "is_complete": is_complete_solution(text),  # Smart detection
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
        combined_text = partial_text + delta
        
        return {
            "text": combined_text,
            "delta": delta,
            "is_complete": is_complete_solution(combined_text),  # Smart detection
            "actual_tokens": _rough_token_count(combined_text)
        }