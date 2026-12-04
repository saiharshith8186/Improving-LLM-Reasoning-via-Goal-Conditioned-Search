# run_pipeline.py (debug / minimal)
import os
from pipeline import Config, GoalConditionedPipeline

if __name__ == "__main__":
    # absolute path to your local LoRA folder
    adapter_abs = os.path.abspath("qwen_weights")

    print(">>> START run_pipeline.py")
    print(f">>> Using adapter at: {adapter_abs}")
    assert os.path.exists(os.path.join(adapter_abs, "adapter_config.json")), "adapter_config.json missing in qwen_weights"

    cfg = Config(
        question="Solve for x: 3x^2 - 12x + 9 = 0. Put the final answer in \\boxed{}.",
        base_model_name="meta-llama/Llama-3.2-3B-Instruct",
        # keep tiny for a fast CPU test
        num_rollouts=1,
        rollout_len=40,
        temperature=0.7,
        top_p=0.95,
        keep_top_k=1,
        extra_tokens=40,
        max_rounds=1,   # single continuation round

        qwen_ctrl_base="Qwen/Qwen2.5-0.5B-Instruct",
        qwen_adapter_dir=adapter_abs,

        save_dir="./outputs",
        run_name="llama3_local_test",
    )

    print(">>> Initializing pipeline …")
    pipe = GoalConditionedPipeline(cfg)
    print(">>> Pipeline initialized. Starting run() …")
    result = pipe.run()
    print(">>> run() finished.")

    print("\n=== BEST ROLLOUT ===")
    print(f"confidence: {result['best']['confidence']:.3f} | "
          f"p_yes: {result['best']['p_yes']:.3f} | p_no: {result['best']['p_no']:.3f}")
    print("\n--- TEXT (truncated) ---")
    print(result["best"]["text"][:800])
