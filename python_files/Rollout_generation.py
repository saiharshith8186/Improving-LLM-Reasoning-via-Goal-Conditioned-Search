"""
Ollama API (http://localhost:11434/api/generate).

Examples:
  python Rollout_generation.py --prompt "What is 2+2?" --rollout_length 50
  python Rollout_generation.py --prompt "Explain backpropagation" --model_name llama3.2 --rollout_length 100



  python Rollout_generation.py --prompt "Solve for x: 3x^2 - 12x + 9 = 0." --rollout_length 124

# 2. Word problem requiring detailed reasoning
python Rollout_generation.py --prompt "A train travels 120 miles in 2 hours. If it increases its speed by 20 mph for the next 3 hours, how far will it travel in total? Explain each step." --rollout_length 124

# 3. Proof-style question
python Rollout_generation.py \
  --prompt "Prove that the sum of two even numbers is always even. Show your reasoning step by step." \
  --rollout_length 124

# 4. Complex calculation
python Rollout_generation.py \
  --prompt "Calculate (15 × 23) + (48 ÷ 6) - (7^2). Show each calculation step clearly." \
  --rollout_length 124  



"""

import os
import time
import requests
import ujson as json
from dataclasses import dataclass
from typing import List, Dict, Any
from tqdm import tqdm
import tyro


@dataclass
class RolloutArgs:
    prompt: str = ""
    prompts_file: str = ""
    output_path: str = "rollouts_output.jsonl"
    model_name: str = "llama3:8b"   
    num_rollouts: int = 4
    rollout_length: int = 62  # target token count
    temperature: float = 0.8
    top_p: float = 0.95
    verbose: bool = True
    show_rollouts: bool = False
    seed: int = 1337
    allow_early_stopping: bool = False  # Set to True to allow model to stop early


def format_prompt(prompt: str) -> str:
    return f"Please think step-by-step and put your final answer within \\boxed{{}}.\n\nQuestion: {prompt}\nAnswer:"


class RolloutGeneratorOllama:
    def __init__(self, args: RolloutArgs):
        self.args = args
        self.api_url = "http://localhost:11434/api/generate"

        if self.args.verbose:
            print(f"Testing connection to local Ollama model: {args.model_name}")

        # Check Ollama daemon availability
        try:
            tags_resp = requests.get("http://localhost:11434/api/tags", timeout=5)
            if tags_resp.status_code != 200:
                raise ValueError(f"Ollama not responding: {tags_resp.status_code}")
        except requests.exceptions.RequestException as e:
            raise SystemExit(
                f" Could not connect to Ollama at {self.api_url}\n"
                f"Make sure Ollama Desktop is running.\nError: {e}"
            )

        # Try to load the model with retries (wait up to 2 minutes)
        for attempt in range(12):  # 12 × 10s = 120s total
            try:
                response = requests.post(
                    self.api_url,
                    json={"model": self.args.model_name, "prompt": "ping", "stream": False},
                    timeout=60,  # allow long load time
                )
                if response.status_code == 200:
                    print(" Connected to Ollama successfully!\n")
                    return
                elif response.status_code == 404:
                    print(f" Model '{self.args.model_name}' not found locally.")
                    print("Run this to pull it:\n  ollama pull llama3.2\n")
                    raise SystemExit()
                else:
                    print(f"Waiting for Ollama... (attempt {attempt+1})")
                    time.sleep(10)
            except requests.exceptions.ReadTimeout:
                print(f" Model still loading (attempt {attempt+1}/12)...")
                time.sleep(10)
        raise SystemExit(" Ollama did not respond within 2 minutes. Try again after model fully loads.")

    def count_tokens_roughly(self, text: str) -> int:
        """Rough token count estimate """
        return max(1, len(text) // 4)

    def generate_one(self, prompt: str) -> Dict[str, Any]:
        start = time.time()
        
        generated_text = ""
        current_prompt = prompt
        tokens_generated = 0
        
        # Iteratively generate until we hit the target token count
        while tokens_generated < self.args.rollout_length:
            
            remaining_tokens = self.args.rollout_length - tokens_generated
            
            # Generate the next chunk
            payload = {
                "model": self.args.model_name,
                "prompt": current_prompt,
                "temperature": self.args.temperature,
                "top_p": self.args.top_p,
                "num_predict": remaining_tokens,
                "stream": False,
            }
            
            try:
                response = requests.post(self.api_url, json=payload, timeout=120)
                if response.status_code != 200:
                    break
                    
                data = response.json()
                chunk = data.get("response", "") 
                
                if not chunk:  # Model has nothing more to generate
                    break
                
                generated_text += chunk
                tokens_generated = self.count_tokens_roughly(generated_text)
                
                # If model stopped early but we need more tokens, continue generation
                if tokens_generated < self.args.rollout_length:

                    if chunk.strip().endswith((".", "!", "?", "$", "}")):
                        # Model seems to have finished - force continuation
                        current_prompt = prompt + generated_text + " Furthermore,"
                    else:
                        # Continue from where we left off
                        current_prompt = prompt + generated_text
                else:
                    break
                    
            except Exception as e:
                if self.args.verbose:
                    print(f"Error during generation: {e}")
                break
        
        # Ensure we don't exceed the target
        actual_tokens = self.count_tokens_roughly(generated_text)
        was_truncated = False
        
        if actual_tokens > self.args.rollout_length:
            # Truncate to approximately the target token count
            target_chars = self.args.rollout_length * 4
            generated_text = generated_text[:target_chars]
            actual_tokens = self.args.rollout_length
            was_truncated = True
        
        return {
            "text": generated_text,
            "actual_tokens": actual_tokens,
            "target_tokens": self.args.rollout_length,
            "generation_time": time.time() - start,
            "is_complete": "\\boxed{" in generated_text,
            "was_truncated": was_truncated
        }

    def generate_rollouts(self, user_prompt: str) -> Dict[str, Any]:
        formatted = format_prompt(user_prompt)
        if self.args.verbose:
            print("="*80)
            print(f"Prompt: {user_prompt}")
            print(f"Generating {self.args.num_rollouts} rollouts using model '{self.args.model_name}'")
            print(f"Target length: {self.args.rollout_length} tokens")
            print(f"Early stopping: {'Allowed' if self.args.allow_early_stopping else 'Prevented'}")
            print("="*80)

        rollouts = []
        iterator = tqdm(range(self.args.num_rollouts), desc="Generating rollouts") if self.args.verbose else range(self.args.num_rollouts)
        for i in iterator:
            out = self.generate_one(formatted)
            rollouts.append({"rollout_id": i, **out})
            if self.args.show_rollouts:
                self._display_rollout(rollouts[-1])
            time.sleep(0.2)
        
        # Calculate statistics
        token_counts = [r["actual_tokens"] for r in rollouts]
        avg_tokens = sum(token_counts) / len(token_counts) if token_counts else 0
        
        return {
            "prompt": user_prompt, 
            "rollouts": rollouts, 
            "model": self.args.model_name,
            "target_tokens": self.args.rollout_length,
            "avg_actual_tokens": avg_tokens,
            "num_truncated": sum(1 for r in rollouts if r.get("was_truncated", False))
        }

    def _display_rollout(self, rollout: Dict[str, Any]):
        print("\n" + "─"*80)
        status = "✓ Complete" if rollout['is_complete'] else "… Incomplete"
        truncated = " [TRUNCATED]" if rollout.get('was_truncated', False) else ""
        print(f"Rollout {rollout['rollout_id']+1}: {rollout['actual_tokens']}/{rollout['target_tokens']} tokens | {status}{truncated}")
        print("─"*80)
        preview = rollout['text'][:400]
        if len(rollout['text']) > 400:
            preview += "..."
        print(preview + "\n")

    @staticmethod
    def save_results(results: Dict[str, Any], output_path: str):
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(results, ensure_ascii=False) + "\n")
        print(f" Results saved to {output_path}")


def display_summary(results: Dict[str, Any]):
    print("\n" + "="*80)
    print(f"ROLLOUTS SUMMARY - Model: {results['model']}")
    print("="*80 + "\n")
    print(f"Target tokens per rollout: {results['target_tokens']}")
    print(f"Average actual tokens: {results['avg_actual_tokens']:.1f}")
    print(f"Number truncated: {results['num_truncated']}/{len(results['rollouts'])}\n")
    
    for r in results["rollouts"]:
        status = " Complete" if r["is_complete"] else "… Incomplete"
        truncated = " [TRUNCATED]" if r.get('was_truncated', False) else ""
        print(f"- Rollout {r['rollout_id']+1}: {r['actual_tokens']}/{r['target_tokens']} tokens | {status}{truncated}")
        print(f"  Preview: {r['text'][:100].replace(chr(10),' ')}...\n")


def main(args: RolloutArgs):
    if not args.prompt:
        print(" Please provide a prompt using --prompt")
        return

    gen = RolloutGeneratorOllama(args)
    results = gen.generate_rollouts(args.prompt)
    display_summary(results)
    gen.save_results(results, args.output_path)


if __name__ == "__main__":
    args = tyro.cli(RolloutArgs)
    main(args)
