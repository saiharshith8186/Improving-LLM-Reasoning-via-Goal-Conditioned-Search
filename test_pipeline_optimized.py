"""
Enhanced pipeline with clean, organized output for analysis.
Uses P(yes) as score instead of confidence.
Creates two files:
1. detailed_analysis.json - Complete data
2. summary_report.txt - Human-readable summary

"""
import os
import json
from datetime import datetime
from dataclasses import dataclass
from typing import List, Dict, Any
from tqdm import tqdm
from hf_rollout import HFBaseGenerator, format_prompt
from qwen_scorer import QwenYesNoScorer

@dataclass
class Config:
    question: str
    base_model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    num_rollouts: int = 4
    rollout_len: int = 40
    temperature: float = 0.5
    top_p: float = 0.95
    keep_top_k: int = 2
    extra_tokens: int = 20
    qwen_ctrl_base: str = "Qwen/Qwen2.5-0.5B-Instruct"
    qwen_adapter_dir: str = "/home/alouis6/nlp/value_function_model"
    save_dir: str = "./outputs"
    run_name: str = "run"
    max_total_tokens: int = 10000
    verbose: bool = True 

class CleanPipeline:
    """Pipeline with organized output structure using P(yes) as score."""
    
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.rounds_data = []
        self.score_cache = {}  # Cache for identical rollouts
        self.cache_hits = 0
        self.cache_misses = 0
        
        print("Initializing models...")
        self.base = HFBaseGenerator(cfg.base_model_name)
        self.verifier = QwenYesNoScorer(cfg.qwen_ctrl_base, cfg.qwen_adapter_dir)
        self.base_prompt = format_prompt(cfg.question)
        print("Models loaded\n")
    
    def _score(self, rollouts: List[Dict]) -> List[Dict]:
        """Score and sort rollouts with caching for identical texts."""
        scored = []
        
        for i, r in enumerate(rollouts, 1):
            # Create cache key from the rollout text
            cache_key = r["text"]
            
            if cache_key in self.score_cache:
                # Use cached score
                p_yes, p_no = self.score_cache[cache_key]
                self.cache_hits += 1
                if self.cfg.verbose and i == 1:
                    print(f"  Cache hit for rollout {i} (saved scoring call)")
            else:
                # Compute new score
                p_yes, p_no = self.verifier.yes_no_prob(
                    self.cfg.question, 
                    r["text"]
                )
                # Cache the result
                self.score_cache[cache_key] = (p_yes, p_no)
                self.cache_misses += 1
            
            r_scored = {
                **r,
                "p_yes": round(p_yes, 4),
                "p_no": round(p_no, 4),
                "score": round(p_yes, 4),
            }
            scored.append(r_scored)
        
        return sorted(scored, key=lambda x: x["score"], reverse=True)
    
    def run(self):
        """Run pipeline until answer found OR token budget exhausted."""
        
        cfg = self.cfg
        all_rollouts_ever_generated = []
        total_tokens_generated = 0
        MAX_TOTAL_TOKENS = cfg.max_total_tokens
        
        # ROUND 0
        print("="*80)
        print(f"ROUND 0: Generating {cfg.num_rollouts} initial rollouts")
        print(f"Token Budget: 0/{MAX_TOTAL_TOKENS}")
        print("="*80)
        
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
        self._print_cache_stats()
        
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
        
        # ROUNDS 1-N
        rnd = 0
        while total_tokens_generated < MAX_TOTAL_TOKENS:
            rnd += 1
            
            print("\n" + "="*80)
            print(f"ROUND {rnd}: Continuing {len(current)} best rollouts x {cfg.num_rollouts//len(current)} children each = {cfg.num_rollouts} total")
            print(f"Token Budget: {total_tokens_generated}/{MAX_TOTAL_TOKENS} ({(total_tokens_generated/MAX_TOTAL_TOKENS)*100:.1f}%)")
            print("="*80)
            
            parent_ids = [r["rollout_id"] for r in current]
            
            # Calculate how many children per parent to get exactly cfg.num_rollouts total
            children_per_parent = cfg.num_rollouts // len(current)
            
            new_rollouts = []
            for parent_idx, parent in enumerate(tqdm(current, desc="Expanding", ncols=80)):
                for j in range(children_per_parent):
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
            
            print(f"Generated {len(new_rollouts)} rollouts (target was {cfg.num_rollouts})")
            
            scored_new = self._score(new_rollouts)
            all_rollouts_ever_generated.extend(scored_new)
            
            round_data = self._create_round_summary(rnd, scored_new, cfg.keep_top_k, parent_ids)
            self.rounds_data.append(round_data)
            self._print_round_table(round_data)
            self._print_cache_stats()
            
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
        
        print(f"\nToken budget exhausted without finding #### answer")
        best_overall = max(all_rollouts_ever_generated, key=lambda x: x["score"])
        
        print(f"\nFinal Statistics:")
        print(f"  Total rounds: {rnd + 1}")
        print(f"  Total tokens: {total_tokens_generated}/{MAX_TOTAL_TOKENS}")
        print(f"  Total rollouts: {len(all_rollouts_ever_generated)}")
        print(f"  Found #### answer: No")
        self._print_cache_stats()
        
        return self._save_results(
            best_overall, 
            all_rollouts_ever_generated, 
            f"Token budget exhausted ({total_tokens_generated}/{MAX_TOTAL_TOKENS})"
        )
    
    def _print_cache_stats(self):
        """Print cache hit/miss statistics."""
        total_calls = self.cache_hits + self.cache_misses
        if total_calls > 0:
            hit_rate = (self.cache_hits / total_calls) * 100
            print(f"Score Cache: {self.cache_hits} hits, {self.cache_misses} misses ({hit_rate:.1f}% hit rate)")
    
    def _create_round_summary(self, round_num: int, rollouts: List[Dict], 
                             keep_k: int, parent_ids: List[str]) -> Dict:
        """Create clean round summary."""
        
        kept = rollouts[:keep_k]
        pruned = rollouts[keep_k:]
        
        return {
            "round": round_num,
            "parent_rollouts": parent_ids if parent_ids else None,
            "total_generated": len(rollouts),
            "kept": len(kept),
            "pruned": len(pruned),
            "best_score": rollouts[0]["score"],
            "avg_score": round(sum(r["score"] for r in rollouts) / len(rollouts), 4),
            "rollouts": [
                {
                    "id": r["rollout_id"],
                    "parent": r.get("parent_id"),
                    "score": r["score"],
                    "p_yes": r["p_yes"],
                    "p_no": r["p_no"],
                    "status": "KEPT" if r in kept else "PRUNED",
                    "has_answer": r["is_complete"],
                    "tokens": r["actual_tokens"],
                    "text": r["text"]
                }
                for r in rollouts
            ]
        }
    
    def _print_round_table(self, round_data: Dict):
        """Print formatted table for round."""
        
        if not self.cfg.verbose:
            return
        
        print(f"\nRound {round_data['round']} Results:")
        if round_data['parent_rollouts']:
            print(f"Parents: {', '.join(round_data['parent_rollouts'])}")
        
        print("-"*95)
        print(f"{'Rank':<6} {'Rollout ID':<25} {'Status':<8} {'Score':<8} {'P(yes)':<8} {'P(no)':<8} {'Answer':<8}")
        print("-"*95)
        
        for i, r in enumerate(round_data["rollouts"][:10], 1):
            status = "KEPT" if r["status"] == "KEPT" else "PRUNE"
            answer = "YES" if r["has_answer"] else "NO"
            
            print(f"{i:<6} {r['id']:<25} {status:<8} "
                  f"{r['score']:>6.3f}  {r['p_yes']:>6.3f}  "
                  f"{r['p_no']:>6.3f}  {answer:<8}")
        
        if len(round_data["rollouts"]) > 10:
            print(f"... {len(round_data['rollouts']) - 10} more rollouts")
        
        print("-"*95)
        print(f"Stats: Best={round_data['best_score']:.3f}, "
              f"Avg={round_data['avg_score']:.3f}, "
              f"Kept={round_data['kept']}, Pruned={round_data['pruned']}")
    
    def _save_results(self, best: Dict, all_rollouts: list, reason: str):
        """Save organized results and display final output."""
        
        os.makedirs(self.cfg.save_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if self.cfg.verbose:
            print("\n" + "="*80)
            print("FINAL SELECTED ROLLOUT")
            print("="*80)
            print(f"Rollout ID: {best['rollout_id']}")
            print(f"Score (P(yes)): {best['score']:.3f}")
            print(f"P(incorrect): {best['p_no']:.3f}")
            print(f"Has #### answer: {best['is_complete']}")
            print(f"Reason: {reason}")
            print("\n" + "-"*80)
            print("FULL LLM OUTPUT (Final Reasoning):")
            print("-"*80)
            print(best['text'])
            print("-"*80)
            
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
                    "top_p": self.cfg.top_p
                },
                "cache_stats": {
                    "cache_hits": self.cache_hits,
                    "cache_misses": self.cache_misses,
                    "hit_rate": (self.cache_hits / (self.cache_hits + self.cache_misses) * 100) if (self.cache_hits + self.cache_misses) > 0 else 0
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
            f.write("VALUE-GUIDED PIPELINE SUMMARY\n")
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
            f.write(f"Tokens per initial: {cfg['tokens_per_initial']}\n")
            f.write(f"Tokens per continuation: {cfg['tokens_per_continuation']}\n")
            f.write(f"Temperature: {cfg['temperature']}\n")
            f.write(f"Top P: {cfg['top_p']}\n\n")
            
            f.write("-"*80 + "\n")
            f.write("CACHE EFFICIENCY\n")
            f.write("-"*80 + "\n")
            cache = output['metadata']['cache_stats']
            f.write(f"Cache hits: {cache['cache_hits']}\n")
            f.write(f"Cache misses: {cache['cache_misses']}\n")
            f.write(f"Hit rate: {cache['hit_rate']:.1f}%\n")
            f.write(f"Scoring calls saved: {cache['cache_hits']}\n\n")
            
            f.write("-"*80 + "\n")
            f.write("ROUND-BY-ROUND ANALYSIS\n")
            f.write("-"*80 + "\n\n")
            
            for rd in output['round_by_round']:
                f.write(f"Round {rd['round']}:\n")
                if rd['parent_rollouts']:
                    f.write(f"  Parents: {', '.join(rd['parent_rollouts'])}\n")
                f.write(f"  Generated: {rd['total_generated']} rollouts\n")
                f.write(f"  Kept: {rd['kept']}, Pruned: {rd['pruned']}\n")
                f.write(f"  Best score: {rd['best_score']:.3f}\n")
                f.write(f"  Avg score: {rd['avg_score']:.3f}\n\n")
                
                f.write(f"  Top 5 Rollouts:\n")
                for i, r in enumerate(rd['rollouts'][:5], 1):
                    status_mark = "KEPT" if r['status'] == "KEPT" else "PRUNE"
                    f.write(f"    {i}. {r['id']:<25} {status_mark:<8} "
                           f"score={r['score']:.3f} P(yes)={r['p_yes']:.3f}\n")
                f.write("\n")
            
            f.write("="*80 + "\n")
            f.write("FINAL RESULT\n")
            f.write("="*80 + "\n\n")
            
            result = output['final_result']
            f.write(f"Selected: {result['selected_rollout']}\n")
            f.write(f"Score (P(yes)): {result['score']:.3f}\n")
            f.write(f"P(correct): {result['p_yes']:.3f}\n")
            f.write(f"P(incorrect): {result['p_no']:.3f}\n")
            f.write(f"Has #### answer: {result['has_hash_answer']}\n")
            f.write(f"Stopping reason: {result['stopping_reason']}\n\n")
            
            f.write("Full reasoning:\n")
            f.write("-"*80 + "\n")
            f.write(result['full_reasoning'])
            f.write("\n" + "-"*80 + "\n\n")
            
            f.write("="*80 + "\n")
            f.write("SUMMARY STATISTICS\n")
            f.write("="*80 + "\n\n")
            
            summary = output['summary']
            f.write(f"Total rounds completed: {summary['total_rounds']}\n")
            f.write(f"Total rollouts generated: {summary['total_rollouts_generated']}\n")
            f.write(f"Score progression: {' -> '.join([f'{c:.3f}' for c in summary['score_progression']])}\n")
            f.write(f"Total improvement: {summary['improvement']:+.3f}\n\n")
            
            f.write("-"*80 + "\n")
            f.write("KEY INSIGHTS\n")
            f.write("-"*80 + "\n\n")
            
            if summary['improvement'] > 0.1:
                f.write("Score improved significantly over rounds\n")
            elif summary['improvement'] > 0:
                f.write("Score improved slightly over rounds\n")
            else:
                f.write("No score improvement (value function may need tuning)\n")
            
            f.write(f"Pipeline used {summary['total_rollouts_generated']} rollouts to reach solution\n")
            
            if result['has_hash_answer']:
                f.write("Found complete answer with #### notation\n")
            else:
                f.write("No #### answer found, returned best reasoning\n")
            
            cache = output['metadata']['cache_stats']
            if cache['cache_hits'] > 0:
                f.write(f"\nScore caching saved {cache['cache_hits']} redundant scoring calls ({cache['hit_rate']:.1f}% hit rate)\n")

def main():
    question = input("Enter your math problem (or press Enter for default): ").strip()
    if not question:
        question = "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?"
    
    config = Config(
        question=question,
        base_model_name="Qwen/Qwen2.5-7B-Instruct",
        num_rollouts=4,  # Now generates exactly 4 rollouts per iteration
        rollout_len=40,
        temperature=0.3,
        top_p=0.9,
        keep_top_k=2,
        extra_tokens=40,
        qwen_adapter_dir="/home/alouis6/nlp/value_function_model",
        save_dir="./outputs",
        run_name="gsm8k",
        max_total_tokens=10000
    )
    
    print("="*80)
    print("VALUE-GUIDED PIPELINE ")
    print("="*80)
    print(f"Question: {question}")
    print(f"Token Budget: {config.max_total_tokens}")
    print(f"Rollouts per iteration: {config.num_rollouts}")

    print("="*80 + "\n")
    
    pipeline = CleanPipeline(config)
    result = pipeline.run()
    
    print("\n" + "="*80)
    print("PIPELINE COMPLETE")
    print("="*80)

if __name__ == "__main__":
    main()