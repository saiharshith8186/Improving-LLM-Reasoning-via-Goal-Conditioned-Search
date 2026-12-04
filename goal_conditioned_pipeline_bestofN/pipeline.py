# pipeline.py
import os, json, re
from dataclasses import dataclass
from typing import List, Dict, Any
from tqdm import tqdm

from hf_rollout import HFBaseGenerator, format_prompt

from qwen_voter import QwenMajorityVoter

FINAL_TAG = "####"  # <<< new

@dataclass
class Config:
    # task
    question: str

    # base generation (LLAMA 3.2-3B)
    base_model_name: str = "meta-llama/Llama-3.2-3B-Instruct"
    num_rollouts: int = 2
    rollout_len: int = 60
    temperature: float = 0.7
    top_p: float = 0.95

    # continuation
    keep_top_k: int = 1
    extra_tokens: int = 60
    max_rounds: int = 2

    # voting verifier (Qwen 0.5B + LoRA)
    qwen_ctrl_base: str = "Qwen/Qwen2.5-0.5B-Instruct"
    qwen_adapter_dir: str = "./qwen_weights"
    num_votes: int = 4
    vote_threshold: int | None = None   # None -> majority
    vote_temperature: float = 0.7
    vote_top_p: float = 0.9

    # IO
    save_dir: str = "./outputs"
    run_name: str = "llama32_3b_vote_run"

class GoalConditionedPipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        os.makedirs(cfg.save_dir, exist_ok=True)
        self.base = HFBaseGenerator(cfg.base_model_name, device_map="cpu")
        self.voter = QwenMajorityVoter(
            base_model_name=cfg.qwen_ctrl_base,
            adapter_dir=cfg.qwen_adapter_dir,
            device_map="cpu",
            num_votes=cfg.num_votes,
            temperature=cfg.vote_temperature,
            top_p=cfg.vote_top_p,
        )
        self.base_prompt = format_prompt(cfg.question)
        self._thresh = cfg.vote_threshold if cfg.vote_threshold is not None else ((cfg.num_votes + 1) // 2)

    def _final_detect(self, text: str) -> bool:
        # A line beginning with #### followed by some non-space
        return re.search(rf"(?m)^{re.escape(FINAL_TAG)}\s*\S+", text) is not None

    def _autosave_round(self, history, round_idx):
        path = os.path.join(self.cfg.save_dir, f"{self.cfg.run_name}_round{round_idx}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"question": self.cfg.question, "history": history}, f, ensure_ascii=False, indent=2)
        print(f"[autosave] wrote {path}")

    def _vote_rollouts(self, rollouts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        voted = []
        for r in tqdm(rollouts, desc=f"Voting (K={self.cfg.num_votes})"):
            # Short-circuit: if we already have a final answer line, count it as YES for all votes
            if self._final_detect(r["text"]):
                r_v = {**r, "yes": self.cfg.num_votes, "no": 0, "label": "yes"}
                voted.append(r_v)
                continue
            res = self.voter.vote(self.cfg.question, r["text"])
            r_v = {**r, "yes": res["yes"], "no": res["no"], "label": res["label"]}
            voted.append(r_v)

        voted.sort(key=lambda x: (x["yes"], len(x["text"])), reverse=True)
        return voted

    def run(self) -> Dict[str, Any]:
        cfg = self.cfg
        history: List[Dict[str, Any]] = []

        # round 0: initial rollouts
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

        voted = self._vote_rollouts(init_rollouts)
        history.append({"round": 0, "rollouts": voted})
        self._autosave_round(history, 0)

        for r in voted:
            if r["is_complete"] and self._final_detect(r["text"]):
                return self._save_and_return(history, r, "final answer in round 0")

        # iterative rounds
        current = voted
        for rnd in range(1, cfg.max_rounds + 1):
            passed = [x for x in current if x["yes"] >= self._thresh]
            if not passed:
                passed = current[: max(2, cfg.keep_top_k)]
            parents = passed[: cfg.keep_top_k]

            new_rollouts = []
            for parent in tqdm(parents, desc=f"Continue top-{len(parents)} (round {rnd})"):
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

            voted_new = self._vote_rollouts(new_rollouts)
            history.append({"round": rnd, "from": [p["rollout_id"] for p in parents], "rollouts": voted_new})
            self._autosave_round(history, rnd)

            for r in voted_new:
                if r["is_complete"] and self._final_detect(r["text"]):
                    return self._save_and_return(history, r, f"final answer at round {rnd}")

            current = voted_new

        best_overall = max(
            (r for rd in history for r in rd["rollouts"]),
            key=lambda x: (x["yes"], len(x["text"]))
        )
        return self._save_and_return(history, best_overall, "max rounds reached")

    def _save_and_return(self, history: List[Dict[str, Any]], best: Dict[str, Any], reason: str) -> Dict[str, Any]:
        out = {
            "question": self.cfg.question,
            "best": {
                "rollout_id": best["rollout_id"],
                "yes": best["yes"],
                "no": best["no"],
                "label": best["label"],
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


