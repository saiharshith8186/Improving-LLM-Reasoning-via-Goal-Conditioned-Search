# pipeline.py
import os, json
from dataclasses import dataclass
from typing import List, Dict, Any
from tqdm import tqdm

from hf_rollout import HFBaseGenerator, format_prompt
from qwen_scorer import QwenYesNoScorer

@dataclass
class Config:
    # main task
    question: str

    # base generation (Qwen 3 as main model)
    base_model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    num_rollouts: int = 4
    rollout_len: int = 120
    temperature: float = 0.7
    top_p: float = 0.95

    # selection / iterative continuation
    keep_top_k: int = 2
    extra_tokens: int = 110
    max_rounds: int = 3

    # verifier (fine-tuned LoRA)
    qwen_ctrl_base: str = "Qwen/Qwen2.5-0.5B-Instruct"
    qwen_adapter_dir: str = "./qwen_weights"

    # IO
    save_dir: str = "./outputs"
    run_name: str = "qwen_pipeline_run"

class GoalConditionedPipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        os.makedirs(cfg.save_dir, exist_ok=True)

        # base generator (Qwen 3 as main model)
        self.base = HFBaseGenerator(cfg.base_model_name)

        # verifier (Qwen 0.5B + your LoRA)
        self.verifier = QwenYesNoScorer(cfg.qwen_ctrl_base, cfg.qwen_adapter_dir)

        # static formatted prompt
        self.base_prompt = format_prompt(cfg.question)

    def _score(self, rollouts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        scored = []
        for r in tqdm(rollouts, desc="Scoring rollouts"):
            p_yes, p_no = self.verifier.yes_no_prob(self.cfg.question, r["text"])
            r_scored = {**r, "p_yes": p_yes, "p_no": p_no, "confidence": p_yes - p_no}
            scored.append(r_scored)
        return sorted(scored, key=lambda x: x["confidence"], reverse=True)

    def _final_detect(self, text: str) -> bool:
        return "\\boxed{" in text

    def run(self) -> Dict[str, Any]:
        cfg = self.cfg
        history: List[Dict[str, Any]] = []

        # ----- round 0: initial rollouts
        init_rollouts = []
        for i in tqdm(range(cfg.num_rollouts), desc="Initial rollouts"):
            out = self.base.generate_once(
                formatted_prompt=self.base_prompt,
                target_tokens=cfg.rollout_len,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
            )
            out["rollout_id"] = f"r0_{i}"
            init_rollouts.append(out)

        scored = self._score(init_rollouts)
        history.append({"round": 0, "rollouts": scored})

        # quick success
        for r in scored:
            if r["is_complete"] and self._final_detect(r["text"]):
                return self._save_and_return(history, r, "final answer found in round 0")

        # ----- iterative rounds
        current = scored
        for rnd in range(1, cfg.max_rounds + 1):
            top = current[: cfg.keep_top_k]

            new_rollouts = []
            for parent in tqdm(top, desc=f"Continue top-{cfg.keep_top_k} (round {rnd})"):
                for j in range(cfg.num_rollouts):
                    cont = self.base.continue_from(
                        base_prompt=self.base_prompt,
                        partial_text=parent["text"],
                        extra_tokens=cfg.extra_tokens,
                        temperature=cfg.temperature,
                        top_p=cfg.top_p,
                    )
                    cont["rollout_id"] = f"r{rnd}_{parent['rollout_id']}_{j}"
                    new_rollouts.append(cont)

            scored_new = self._score(new_rollouts)
            history.append({"round": rnd, "from": [x["rollout_id"] for x in top], "rollouts": scored_new})

            best_now = scored_new[0]
            if best_now["is_complete"] and self._final_detect(best_now["text"]):
                return self._save_and_return(history, best_now, f"final answer found at round {rnd}")

            current = scored_new

        # if no boxed answer, return best overall
        best_overall = max((r for rd in history for r in rd["rollouts"]), key=lambda x: x["confidence"])
        return self._save_and_return(history, best_overall, "max rounds reached")

    def _save_and_return(self, history: List[Dict[str, Any]], best: Dict[str, Any], reason: str) -> Dict[str, Any]:
        out = {
            "question": self.cfg.question,
            "best": {
                "rollout_id": best["rollout_id"],
                "p_yes": best["p_yes"],
                "p_no": best["p_no"],
                "confidence": best["confidence"],
                "text": best["text"],
            },
            "reason": reason,
            "history": history,
        }
        path = os.path.join(self.cfg.save_dir, f"{self.cfg.run_name}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"\nSaved results → {path}")
        return out
