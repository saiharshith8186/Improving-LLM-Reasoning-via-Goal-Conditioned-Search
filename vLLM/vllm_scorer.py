import os
import json
import pathlib
import torch
from typing import Tuple, List
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

YES_STRINGS = ["yes", "Yes", "YES"]
NO_STRINGS = ["no", "No", "NO"]

def _first_token_ids(tok, words: List[str]) -> List[int]:
    ids = set()
    for w in words:
        enc = tok(w, add_special_tokens=False).input_ids
        if enc:
            ids.add(enc[0])
    return list(ids)


class VLLMQwenScorer:
    """
    Fast batch scoring using vLLM with fine-tuned Qwen value function.
    Computes P(yes), P(no) from logprobs of first token.
    """
    
    def __init__(
        self,
        base_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        adapter_dir: str = "qwen_weights",
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.5,
        max_model_len: int = 2048,
    ):
        """
        Initialize vLLM engine with LoRA adapter.
        
        Args:
            base_model_name: Base Qwen model
            adapter_dir: Path to LoRA adapter weights
            tensor_parallel_size: Number of GPUs
            gpu_memory_utilization: Fraction of GPU memory to use
            max_model_len: Maximum sequence length
        """
        self.adapter_dir = str(pathlib.Path(adapter_dir).resolve())
        print(f"[VLLM SCORER] Loading LoRA from: {self.adapter_dir}")
        
        assert os.path.isdir(self.adapter_dir), f"Adapter dir not found: {self.adapter_dir}"
        assert os.path.exists(os.path.join(self.adapter_dir, "adapter_config.json")), \
            f"Missing adapter_config.json in {self.adapter_dir}"
        
        self.tok = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
        
        self._maybe_apply_adapter_tokens_and_template(self.adapter_dir)
        
        print(f"Loading {base_model_name} with vLLM + LoRA...")
        self.llm = LLM(
            model=base_model_name,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            trust_remote_code=True,
            enable_lora=True,
        )
        print("vLLM scorer ready")
        
        self.yes_ids = _first_token_ids(self.tok, YES_STRINGS)
        self.no_ids = _first_token_ids(self.tok, NO_STRINGS)

    def _maybe_apply_adapter_tokens_and_template(self, adapter_dir: str):
        """Apply additional tokens and chat template from adapter if present."""
        p = pathlib.Path(adapter_dir)

        add_path = p / "added_tokens.json"
        if add_path.exists():
            with open(add_path, "r", encoding="utf-8") as f:
                token_map = json.load(f)
            new_tokens = [t for t in token_map.keys() if t not in self.tok.get_vocab()]
            if new_tokens:
                self.tok.add_tokens(new_tokens)

        tmpl_path = p / "chat_template.jinja"
        if tmpl_path.exists():
            self.tok.chat_template = tmpl_path.read_text(encoding="utf-8")

    def _build_prompt(self, question: str, partial: str) -> str:
        """Build verifier prompt."""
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

    def yes_no_prob_batch(self, 
                         questions: List[str], 
                         partial_reasonings: List[str]) -> List[Tuple[float, float]]:
        """
        Batch score multiple (question, partial_reasoning) pairs.
        
        Args:
            questions: List of math questions
            partial_reasonings: List of partial solutions
            
        Returns:
            List of (p_yes, p_no) tuples
        """
        assert len(questions) == len(partial_reasonings)
        
        prompts = [
            self._build_prompt(q, p) 
            for q, p in zip(questions, partial_reasonings)
        ]
        
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=1,
            logprobs=len(self.tok),
        )
        
        outputs = self.llm.generate(
            prompts, 
            sampling_params,
            lora_request=None if not hasattr(self, 'adapter_dir') else self.adapter_dir
        )
        
        results = []
        for output in outputs:
            if not output.outputs:
                results.append((0.5, 0.5))
                continue
                
            logprobs = output.outputs[0].logprobs
            if not logprobs:
                results.append((0.5, 0.5))
                continue
            
            first_token_logprobs = logprobs[0]
            
            p_yes = sum(
                torch.exp(torch.tensor(lp)).item() 
                for tid, lp in first_token_logprobs.items() 
                if tid in self.yes_ids
            ) if self.yes_ids else 0.0
            
            p_no = sum(
                torch.exp(torch.tensor(lp)).item() 
                for tid, lp in first_token_logprobs.items() 
                if tid in self.no_ids
            ) if self.no_ids else 0.0
            
            z = p_yes + p_no
            if z > 0:
                p_yes, p_no = p_yes / z, p_no / z
            else:
                p_yes, p_no = 0.5, 0.5
            
            results.append((p_yes, p_no))
        
        return results

    def yes_no_prob(self, question: str, partial_reasoning: str) -> Tuple[float, float]:
        """
        Score single (question, partial_reasoning) pair.
        For compatibility with existing code.
        """
        results = self.yes_no_prob_batch([question], [partial_reasoning])
        return results[0]
