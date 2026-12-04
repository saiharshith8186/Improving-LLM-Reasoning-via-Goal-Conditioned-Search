# qwen_voter.py
import math
from typing import Dict, Any
from qwen_scorer import QwenYesNoScorer

class QwenMajorityVoter:
    def __init__(
        self,
        base_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        adapter_dir: str = "qwen_weights",
        device_map: str = "cpu",
        num_votes: int = 4,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ):
        self.num_votes = num_votes
        self.temperature = temperature
        self.top_p = top_p
        self.scorer = QwenYesNoScorer(
            base_model_name=base_model_name,
            adapter_dir=adapter_dir,
            dtype=None,
            device_map=device_map,
        )

    def vote(self, question: str, partial_text: str) -> Dict[str, Any]:
        yes = 0
        no = 0
        # Slightly cooler temps for more consistent label generation
        temps = [0.5, 0.6, 0.7, 0.8][: self.num_votes]
        for k in range(self.num_votes):
            label = self.scorer.yes_no_label(
                question=question,
                partial_reasoning=partial_text,
                temperature=temps[k],
                top_p=self.top_p,
            )
            if label == "yes":
                yes += 1
            else:
                no += 1
        label = "yes" if yes >= math.ceil(self.num_votes / 2) else "no"
        return {"yes": yes, "no": no, "label": label}


