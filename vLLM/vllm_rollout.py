import time
from typing import Dict, Any, List
from vllm import LLM, SamplingParams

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
    
    parts = text.split("####")
    if len(parts) < 2:
        return False
    
    after_hash = parts[-1].strip()
    
    if len(after_hash) < 2:
        return False
    
    last_hash_pos = text.rfind("####")
    text_length = len(text)
    
    if last_hash_pos < (text_length * 0.6):
        return False
    
    return True


class VLLMRolloutGenerator:
    """Fast batch generation using vLLM."""
    
    def __init__(self,
                 model_name="Qwen/Qwen2.5-7B-Instruct",
                 tensor_parallel_size=1,
                 gpu_memory_utilization=0.9,
                 max_model_len=None):
        """
        Initialize vLLM engine.
        
        Args:
            model_name: HuggingFace model name
            tensor_parallel_size: Number of GPUs for tensor parallelism
            gpu_memory_utilization: Fraction of GPU memory to use (0.0-1.0)
            max_model_len: Maximum sequence length (None for model default)
        """
        print(f"Loading {model_name} with vLLM...")
        self.llm = LLM(
            model=model_name,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            trust_remote_code=True,
        )
        print("vLLM engine ready")

    def generate_batch(self, 
                      prompts: List[str],
                      target_tokens: int = 124,
                      temperature: float = 0.7,
                      top_p: float = 0.95,
                      n: int = 1) -> List[List[Dict[str, Any]]]:
        """
        Generate multiple completions for each prompt in batch.
        
        Args:
            prompts: List of prompts to complete
            target_tokens: Target number of new tokens
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            n: Number of completions per prompt
            
        Returns:
            List of lists, where each inner list contains n completions for that prompt
        """
        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=target_tokens,
            n=n,
        )
        
        start = time.time()
        outputs = self.llm.generate(prompts, sampling_params)
        gen_time = time.time() - start
        
        results = []
        for output in outputs:
            prompt_results = []
            for completion_output in output.outputs:
                text = completion_output.text
                prompt_results.append({
                    "text": text,
                    "actual_tokens": _rough_token_count(text),
                    "generation_time": gen_time / len(prompts),
                    "is_complete": is_complete_solution(text),
                })
            results.append(prompt_results)
        
        return results

    def generate_once(self, 
                     formatted_prompt: str,
                     target_tokens: int = 124,
                     temperature: float = 0.7,
                     top_p: float = 0.95) -> Dict[str, Any]:
        """
        Generate single completion (for compatibility with existing code).
        """
        results = self.generate_batch(
            [formatted_prompt],
            target_tokens=target_tokens,
            temperature=temperature,
            top_p=top_p,
            n=1
        )
        return results[0][0]

    def continue_batch(self,
                      base_prompt: str,
                      partial_texts: List[str],
                      extra_tokens: int = 124,
                      temperature: float = 0.7,
                      top_p: float = 0.95,
                      n: int = 1) -> List[List[Dict[str, Any]]]:
        """
        Continue multiple partial texts in batch.
        
        Args:
            base_prompt: Base prompt (formatted question)
            partial_texts: List of partial reasoning texts to continue
            extra_tokens: Number of new tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            n: Number of continuations per partial text
            
        Returns:
            List of lists of continued texts with metadata
        """
        full_prompts = [base_prompt + partial for partial in partial_texts]
        
        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=extra_tokens,
            n=n,
        )
        
        outputs = self.llm.generate(full_prompts, sampling_params)
        
        results = []
        for i, output in enumerate(outputs):
            partial_text = partial_texts[i]
            prompt_results = []
            
            for completion_output in output.outputs:
                delta = completion_output.text
                combined_text = partial_text + delta
                
                prompt_results.append({
                    "text": combined_text,
                    "delta": delta,
                    "is_complete": is_complete_solution(combined_text),
                    "actual_tokens": _rough_token_count(combined_text)
                })
            results.append(prompt_results)
        
        return results

    def continue_from(self,
                     base_prompt: str,
                     partial_text: str,
                     extra_tokens: int = 124,
                     temperature: float = 0.7,
                     top_p: float = 0.95) -> Dict[str, Any]:
        """
        Continue single partial text (for compatibility with existing code).
        """
        results = self.continue_batch(
            base_prompt,
            [partial_text],
            extra_tokens=extra_tokens,
            temperature=temperature,
            top_p=top_p,
            n=1
        )
        return results[0][0]
