import os
import json
from datetime import datetime
from dataclasses import dataclass
from typing import List, Dict, Any
from tqdm import tqdm

from vllm_rollout import VLLMRolloutGenerator, format_prompt
from vllm_scorer import VLLMQwenScorer


@dataclass
class VLLMConfig:
    question: str
    base_model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    num_rollouts: int = 4
    rollout_len: int = 40
    temperature: float = 0.5
    top_p: float = 0.95
    keep_top_k: int = 2
    extra_tokens: int = 20
    qwen_ctrl_base: str = "Qwen/Qwen2.5-0.5B-Instruct"
    qwen_adapter_dir: str = "qwen_weights"
    save_dir: str = "./outputs"
    run_name: str = "run"
    max_total_tokens: int = 10000
    verbose: bool = True
    use_batch: bool = True
    base_tensor_parallel: int = 1
    scorer_tensor_parallel: int = 1
    base_gpu_memory: float = 0.7
    scorer_gpu_memory: float = 0.3


class VLLMPipeline:
    """Optimized pipeline using vLLM with batch processing."""
    
    def __init__(self, cfg: VLLMConfig):
        self.cfg = cfg
        self.rounds_data = []
        
        print("Initializing vLLM models...")
        self.base = VLLMRolloutGenerator(
            cfg.base_model_name,
            tensor_parallel_size=cfg.base_tensor_parallel,
            gpu_memory_utilization=cfg.base_gpu_memory,
        )
        self.verifier = VLLMQwenScorer(
            cfg.qwen_ctrl_base,
            cfg.qwen_adapter_dir,
            tensor_parallel_size=cfg.scorer_tensor_parallel,
            gpu_memory_utilization=cfg.scorer_gpu_memory,
        )
        self.base_prompt = format_prompt(cfg.question)
        print("Models loaded\n")
    
    def _score_batch(self, rollouts: List[Dict]) -> List[Dict]:
        """Score rollouts in batch for maximum speed."""
        if not rollouts:
            return []
        
        questions = [self.cfg.question] * len(rollouts)
        texts = [r["text"] for r in rollouts]
        
        prob_pairs = self.verifier.yes_no_prob_batch(questions, texts)
        
        scored = []
        for r, (p_yes, p_no) in zip(rollouts, prob_pairs):
            r_scored = {
                **r,
                "p_yes": round(p_yes, 4),
                "p_no": round(p_no, 4),
                "score": round(p_yes, 4),
            }
            scored.append(r_scored)
        
        return sorted(scored, key=lambda x: x["score"], reverse=True)
    
    def _score(self, rollouts: List[Dict]) -> List[Dict]:
        """Score rollouts (batch or sequential based on config)."""
        if self.cfg.use_batch:
            return self._score_batch(rollouts)
        
        scored = []
        for i, r in enumerate(rollouts, 1):
            p_yes, p_no = self.verifier.yes_no_prob(
                self.cfg.question, 
                r["text"]
            )
            
            r_scored = {
                **r,
                "p_yes": round(p_yes, 4),
                "p_no": round(p_no, 4),
                "score": round(p_yes, 4),
            }
            scored.append(r_scored)
        
        return sorted(scored, key=lambda x: x["score"], reverse=True)
    
    def run(self):
        """Run optimized pipeline with batch generation."""
        
        cfg = self.cfg
        all_rollouts_ever_generated = []
        total_tokens_generated = 0
        MAX_TOTAL_TOKENS = cfg.max_total_tokens

        print("="*80)
        print(f"ROUND 0: Generating {cfg.num_rollouts} initial rollouts (BATCH MODE)")
        print(f"Token Budget: 0/{MAX_TOTAL_TOKENS}")
        print("="*80)
        
        if cfg.use_batch:
            prompts = [self.base_prompt] * cfg.num_rollouts
            batch_results = self.base.generate_batch(
                prompts,
                target_tokens=cfg.rollout_len,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                n=1
            )
            
            init_rollouts = []
            for i, results in enumerate(batch_results):
                out = results[0]
                out["rollout_id"] = f"r0_{i}"
                init_rollouts.append(out)
                total_tokens_generated += out["actual_tokens"]
        else:
            init_rollouts = []
            for i in tqdm(range(cfg.num_rollouts), desc="Generating", ncols=80):
                if total_tokens_generated >= MAX_TOTAL_TOKENS:
                    print(f"\nToken budget exhausted during initial generation")
                    break
                out = self.base.generate_once(
                    formatted_prompt=self.base_prompt,
                    target_tokens=cfg.rollout_len,
                    temperature=cfg.temperature,
                    top_p=cfg.top_p,
                )
                out["rollout_id"] = f"r0_{i}"
                init_rollouts.append(out)
                total_tokens_generated += out["actual_tokens"]
        
        if not init_rollouts:
            print("No rollouts generated")
            return None
        
        scored = self._score(init_rollouts)
        all_rollouts_ever_generated.extend(scored)
        
        round_data = self._create_round_summary(0, scored, cfg.keep_top_k, [])
        self.rounds_data.append(round_data)
        self._print_round_table(round_data)
        
        print(f"\nTokens used: {total_tokens_generated}/{MAX_TOTAL_TOKENS} ({(total_tokens_generated/MAX_TOTAL_TOKENS)*100:.1f}%)")
        
        if scored[0]["is_complete"]:
            print("\nSolution found in Round 0!")
            return self._save_results(
                scored[0], 
                all_rollouts_ever_generated, 
                f"Solution found in initial rollouts (Tokens: {total_tokens_generated})"
            )
        
        if total_tokens_generated >= MAX_TOTAL_TOKENS:
            print(f"\nToken budget exhausted ({total_tokens_generated} tokens)")
            best = max(all_rollouts_ever_generated, key=lambda x: x["score"])
            return self._save_results(
                best, 
                all_rollouts_ever_generated, 
                f"Token budget exhausted ({total_tokens_generated}/{MAX_TOTAL_TOKENS})"
            )
        
        current = scored[:cfg.keep_top_k]
        
        rnd = 0
        while total_tokens_generated < MAX_TOTAL_TOKENS:
            rnd += 1
            
            print("\n" + "="*80)
            print(f"ROUND {rnd}: Continuing {len(current)} rollouts x {cfg.num_rollouts} children")
            print(f"Token Budget: {total_tokens_generated}/{MAX_TOTAL_TOKENS} ({(total_tokens_generated/MAX_TOTAL_TOKENS)*100:.1f}%)")
            print("="*80)
            
            parent_ids = [r["rollout_id"] for r in current]
            
            if cfg.use_batch:
                partial_texts = []
                parent_map = []
                for parent in current:
                    for j in range(cfg.num_rollouts):
                        partial_texts.append(parent["text"])
                        parent_map.append((parent, j))
                
                if total_tokens_generated + len(partial_texts) * cfg.extra_tokens > MAX_TOTAL_TOKENS:
                    max_allowed = (MAX_TOTAL_TOKENS - total_tokens_generated) // cfg.extra_tokens
                    partial_texts = partial_texts[:max_allowed]
                    parent_map = parent_map[:max_allowed]
                    print(f"Limiting to {max_allowed} continuations due to token budget")
                
                if not partial_texts:
                    print(f"\nToken budget exhausted")
                    break
                
                batch_results = self.base.continue_batch(
                    base_prompt=self.base_prompt,
                    partial_texts=partial_texts,
                    extra_tokens=cfg.extra_tokens,
                    temperature=cfg.temperature,
                    top_p=cfg.top_p,
                    n=1
                )
                
                new_rollouts = []
                for idx, results in enumerate(batch_results):
                    parent, j = parent_map[idx]
                    cont = results[0]
                    cont["rollout_id"] = f"r{rnd}_{parent['rollout_id']}_c{j}"
                    cont["parent_id"] = parent["rollout_id"]
                    new_rollouts.append(cont)
                    total_tokens_generated += cont["actual_tokens"]
            else:
                new_rollouts = []
                for parent in tqdm(current, desc="Expanding", ncols=80):
                    for j in range(cfg.num_rollouts):
                        if total_tokens_generated >= MAX_TOTAL_TOKENS:
                            print(f"\nToken budget reached mid-generation")
                            break
                        
                        cont = self.base.continue_from(
                            base_prompt=self.base_prompt,
                            partial_text=parent["text"],
                            extra_tokens=cfg.extra_tokens,
                            temperature=cfg.temperature,
                            top_p=cfg.top_p,
                        )
                        cont["rollout_id"] = f"r{rnd}_{parent['rollout_id']}_c{j}"
                        cont["parent_id"] = parent["rollout_id"]
                        new_rollouts.append(cont)
                        total_tokens_generated += cont["actual_tokens"]
                    
                    if total_tokens_generated >= MAX_TOTAL_TOKENS:
                        break
            
            if not new_rollouts:
                print(f"\nToken budget exhausted before generating rollouts")
                break
            
            scored_new = self._score(new_rollouts)
            all_rollouts_ever_generated.extend(scored_new)
            
            round_data = self._create_round_summary(rnd, scored_new, cfg.keep_top_k, parent_ids)
            self.rounds_data.append(round_data)
            self._print_round_table(round_data)
            
            tokens_this_round = sum(r['actual_tokens'] for r in new_rollouts)
            print(f"\nTokens used this round: {tokens_this_round}")
            print(f"Total tokens: {total_tokens_generated}/{MAX_TOTAL_TOKENS} ({(total_tokens_generated/MAX_TOTAL_TOKENS)*100:.1f}%)")
            
            if scored_new[0]["is_complete"]:
                print(f"\nSolution found in Round {rnd}!")
                return self._save_results(
                    scored_new[0], 
                    all_rollouts_ever_generated, 
                    f"Solution found in round {rnd} (Tokens: {total_tokens_generated})"
                )
            
            if total_tokens_generated >= MAX_TOTAL_TOKENS:
                print(f"\nToken budget exhausted")
                break
            
            current = scored_new[:cfg.keep_top_k]
        
        print(f"\nMax rounds reached. Selecting best rollout...")
        best = max(all_rollouts_ever_generated, key=lambda x: x["score"])
        return self._save_results(
            best, 
            all_rollouts_ever_generated, 
            f"Token budget exhausted after {rnd} rounds (Tokens: {total_tokens_generated})"
        )

    def _create_round_summary(self, round_num: int, rollouts: List[Dict], 
                             keep_k: int, parent_ids: List[str]) -> Dict:
        """Create summary data for a round."""
        kept = rollouts[:keep_k]
        pruned = rollouts[keep_k:]
        
        rollout_info = []
        for r in rollouts:
            status = "KEPT" if r in kept else "PRUNED"
            rollout_info.append({
                "id": r["rollout_id"],
                "score": r["score"],
                "p_yes": r["p_yes"],
                "p_no": r["p_no"],
                "tokens": r["actual_tokens"],
                "is_complete": r["is_complete"],
                "status": status
            })
        
        return {
            "round": round_num,
            "parent_rollouts": parent_ids,
            "total_generated": len(rollouts),
            "kept": len(kept),
            "pruned": len(pruned),
            "rollouts": rollout_info,
            "best_score": rollouts[0]["score"] if rollouts else 0.0,
            "avg_score": sum(r["score"] for r in rollouts) / len(rollouts) if rollouts else 0.0,
        }

    def _print_round_table(self, round_data: Dict):
        """Print formatted round summary table."""
        print(f"\nRound {round_data['round']} Results:")
        print(f"{'Rank':<6} {'Rollout ID':<25} {'Score':<10} {'P(yes)':<10} {'Status':<8} {'Complete'}")
        print("-"*80)
        
        for i, r in enumerate(round_data['rollouts'][:10], 1):
            complete_mark = "YES" if r['is_complete'] else "NO"
            print(f"{i:<6} {r['id']:<25} {r['score']:>8.3f}  {r['p_yes']:>8.3f}  "
                  f"{r['status']:<8} {complete_mark}")
        
        if len(round_data['rollouts']) > 10:
            print(f"... and {len(round_data['rollouts']) - 10} more rollouts")

    def _save_results(self, best: Dict, all_rollouts: List[Dict], 
                     reason: str) -> Dict:
        """Save comprehensive results to files."""
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        os.makedirs(self.cfg.save_dir, exist_ok=True)
        
        print("\n" + "="*80)
        print("FINAL RESULT")
        print("="*80)
        print(f"Selected Rollout: {best['rollout_id']}")
        print(f"Score (P(yes)): {best['score']:.3f}")
        print(f"P(correct): {best['p_yes']:.3f}")
        print(f"P(incorrect): {best['p_no']:.3f}")
        print(f"Has #### answer: {best['is_complete']}")
        print(f"Stopping reason: {reason}")
        print("\nFull reasoning:")
        print("-"*80)
        print(best["text"])
        print("-"*80)
        
        if self.cfg.verbose and len(all_rollouts) > 1:
            print("\n" + "="*80)
            print("COMPARISON WITH OTHER CANDIDATES")
            print("="*80)
        
        sorted_all = sorted(all_rollouts, key=lambda x: x['score'], reverse=True)
        
        print(f"\n{'Rank':<6} {'Rollout ID':<25} {'Score':<12} {'P(yes)':<10} {'Round':<10} {'Selected?'}")
        print("-"*80)
        for i, r in enumerate(sorted_all[:10], 1):
            selected_mark = "FINAL" if r['rollout_id'] == best['rollout_id'] else ""
            round_num = r['rollout_id'].split('_')[0][1:]
            print(f"{i:<6} {r['rollout_id']:<25} {r['score']:>10.3f}  "
                  f"{r['p_yes']:>8.3f}  {round_num:<10} {selected_mark}")
        
        if len(sorted_all) > 10:
            print(f"... and {len(sorted_all) - 10} more rollouts")
        
        output = {
            "metadata": {
                "timestamp": timestamp,
                "question": self.cfg.question,
                "model": self.cfg.base_model_name,
                "value_function": self.cfg.qwen_ctrl_base,
                "config": {
                    "initial_rollouts": self.cfg.num_rollouts,
                    "keep_best_k": self.cfg.keep_top_k,
                    "max_total_tokens": self.cfg.max_total_tokens,
                    "tokens_per_initial": self.cfg.rollout_len,
                    "tokens_per_continuation": self.cfg.extra_tokens,
                    "temperature": self.cfg.temperature,
                    "top_p": self.cfg.top_p,
                    "use_batch": self.cfg.use_batch,
                }
            },
            
            "final_result": {
                "selected_rollout": best["rollout_id"],
                "score": best["score"],
                "p_yes": best["p_yes"],
                "p_no": best["p_no"],
                "has_hash_answer": best["is_complete"],
                "stopping_reason": reason,
                "full_reasoning": best["text"]
            },
            
            "round_by_round": self.rounds_data,
            
            "summary": {
                "total_rounds": len(self.rounds_data),
                "total_rollouts_generated": sum(r["total_generated"] for r in self.rounds_data),
                "score_progression": [r["best_score"] for r in self.rounds_data],
                "improvement": self.rounds_data[-1]["best_score"] - self.rounds_data[0]["best_score"] if len(self.rounds_data) > 0 else 0
            }
        }
        
        json_path = os.path.join(self.cfg.save_dir, f"{self.cfg.run_name}_{timestamp}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        
        print(f"\nDetailed analysis: {json_path}")
        
        txt_path = json_path.replace(".json", "_summary.txt")
        self._save_text_summary(output, txt_path)
        print(f"Summary report: {txt_path}")
        
        return output
    
    def _save_text_summary(self, output: Dict, filepath: str):
        """Create human-readable summary."""
        
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("="*80 + "\n")
            f.write("VALUE-GUIDED PIPELINE SUMMARY (vLLM)\n")
            f.write("="*80 + "\n\n")
            
            f.write(f"Question: {output['metadata']['question']}\n")
            f.write(f"Timestamp: {output['metadata']['timestamp']}\n")
            f.write(f"Model: {output['metadata']['model']}\n\n")
            
            f.write("-"*80 + "\n")
            f.write("CONFIGURATION\n")
            f.write("-"*80 + "\n")
            cfg = output['metadata']['config']
            f.write(f"Initial rollouts: {cfg['initial_rollouts']}\n")
            f.write(f"Keep best K: {cfg['keep_best_k']}\n")
            f.write(f"Max total tokens: {cfg['max_total_tokens']}\n")
            f.write(f"Batch processing: {cfg['use_batch']}\n\n")
            
            f.write("-"*80 + "\n")
            f.write("FINAL RESULT\n")
            f.write("="*80 + "\n\n")
            
            result = output['final_result']
            f.write(f"Selected: {result['selected_rollout']}\n")
            f.write(f"Score (P(yes)): {result['score']:.3f}\n")
            f.write(f"Has #### answer: {result['has_hash_answer']}\n")
            f.write(f"Stopping reason: {result['stopping_reason']}\n\n")
            
            f.write("Full reasoning:\n")
            f.write("-"*80 + "\n")
            f.write(result['full_reasoning'])
            f.write("\n" + "-"*80 + "\n")


def main():
    question = input("Enter your math problem (or press Enter for default): ").strip()
    if not question:
        question = "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?"
    
    config = VLLMConfig(
        question=question,
        base_model_name="Qwen/Qwen2.5-7B-Instruct",
        num_rollouts=4,
        rollout_len=40,
        temperature=0.5,
        top_p=0.9,
        keep_top_k=2,
        extra_tokens=40,
        qwen_adapter_dir="qwen_weights",
        save_dir="./outputs",
        run_name="vllm_test",
        max_total_tokens=10000,
        use_batch=True,
        base_tensor_parallel=1,
        scorer_tensor_parallel=1,
        base_gpu_memory=0.7,
        scorer_gpu_memory=0.3,
    )
    
    print("="*80)
    print("VALUE-GUIDED PIPELINE (vLLM)")
    print("="*80)
    print(f"Question: {question}")
    print(f"Token Budget: {config.max_total_tokens}")
    print(f"Batch Mode: {config.use_batch}")
    print("="*80 + "\n")
    
    pipeline = VLLMPipeline(config)
    result = pipeline.run()
    
    print("\n" + "="*80)
    print("PIPELINE COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()
