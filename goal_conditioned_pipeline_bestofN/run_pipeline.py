# run_pipeline.py
import os
from pipeline import Config, GoalConditionedPipeline

if __name__ == "__main__":
    adapter_abs = os.path.abspath("qwen_weights")
    print("Using adapter at:", adapter_abs)

    cfg = Config(
        question="Which planet in our solar system is known as the Red Planet? Write the final answer after four hashes like this: #### answer.",

        # base: LLAMA 3.2-3B
        base_model_name="meta-llama/Llama-3.2-3B-Instruct",

        # rollout budget
        num_rollouts=4,
        rollout_len=80,
        temperature=0.7,
        top_p=0.95,
        keep_top_k=2,
        extra_tokens=80,
        max_rounds=4,

        # verifier + voting
        qwen_ctrl_base="Qwen/Qwen2.5-0.5B-Instruct",
        qwen_adapter_dir=adapter_abs,
        num_votes=4,
        vote_threshold=None,   # majority
        vote_temperature=0.7,
        vote_top_p=0.9,

        save_dir="./outputs",
        run_name="llama32_3b_vote_run",
    )

    pipe = GoalConditionedPipeline(cfg)
    result = pipe.run()

    print("\n=== BEST ROLLOUT (majority vote) ===")
    print(f"votes: YES={result['best']['yes']}  NO={result['best']['no']}  label={result['best']['label']}")
    print("\n--- TEXT (truncated) ---")
    print(result["best"]["text"][:1200])

