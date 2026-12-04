# 🧠 Goal-Conditioned Decoding Pipeline (Hugging Face)

This repository implements a complete **Goal-Conditioned Decoding pipeline** for reasoning with large language models.  
The system integrates a base model that generates reasoning rollouts and a verifier model that evaluates each rollout based on the likelihood of reaching a correct final answer.

The approach is inspired by the idea of combining **generation** and **evaluation** to guide reasoning toward high-confidence solutions.

---

## 📂 Folder Structure

project_root/
├─ hf_rollout.py # Base model wrapper for rollout generation
├─ qwen_scorer.py # Verifier that loads the fine-tuned Qwen 0.5B + LoRA model
├─ pipeline.py # Core orchestration logic (generate → score → continue)
├─ run_pipeline.py # Main entry point and configuration
├─ test_hf_load.py # Model loading and generation sanity check
├─ requirements.txt # Environment setup
├─ outputs/ # Stores generated results
└─ qwen_weights/ # LoRA adapter folder (fine-tuned verifier weights)
├─ adapter_config.json
├─ adapter_model.safetensors
├─ added_tokens.json
└─ chat_template.jinja


---

## ⚙️ Installation

```bash
# Create a virtual environment
py -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

If a model requires authentication (e.g., gated models on Hugging Face):
huggingface-cli login

🧠 Model Configuration
Base Generator (Lmain)

The base model is responsible for generating reasoning rollouts.

Default: Llama-3.2-3B-Instruct

Can be changed in:

run_pipeline.py → base_model_name="meta-llama/Llama-3.2-3B-Instruct"

or directly in hf_rollout.py.

CPU Mode: dtype=torch.float32, device_map="cpu"
GPU / Hybrid Mode: dtype=torch.float16 or bfloat16, device_map="auto"

Verifier (Lctrl)

The verifier model evaluates partial reasoning paths and predicts whether they are likely to lead to correct answers.

Model: Qwen/Qwen2.5-0.5B-Instruct + fine-tuned LoRA

Loaded from the qwen_weights/ directory.

Runs on CPU by default for stability on smaller GPUs.

🚀 Running the Pipeline

Example configuration inside run_pipeline.py:


cfg = Config(
    question="Solve for x: 3x^2 - 12x + 9 = 0. Put the final answer in \\boxed{}.",
    base_model_name="meta-llama/Llama-3.2-3B-Instruct",
    num_rollouts=2,
    rollout_len=60,
    temperature=0.7,
    top_p=0.95,
    keep_top_k=1,
    extra_tokens=60,
    max_rounds=2,
    qwen_ctrl_base="Qwen/Qwen2.5-0.5B-Instruct",
    qwen_adapter_dir=os.path.abspath('qwen_weights'),
    save_dir="./outputs",
    run_name="llama3_local_test",
)

Run the pipeline:
python run_pipeline.py


Output files are stored in:
outputs/llama3_local_test.json

🧩 File-by-File Summary

| File                   | Description                                                                                                                                   |
| ---------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| **`hf_rollout.py`**    | Handles generation using the base model (Llama or Qwen). Includes methods for creating and continuing reasoning rollouts.                     |
| **`qwen_scorer.py`**   | Loads the fine-tuned Qwen 0.5B model with LoRA and computes `P(yes)` and `P(no)` probabilities for verifier scoring.                          |
| **`pipeline.py`**      | Manages the full reasoning loop: generates rollouts, scores them with the verifier, continues the best candidates, and detects final answers. |
| **`run_pipeline.py`**  | Entry script that defines the question, model configuration, and launches the pipeline.                                                       |
| **`test_hf_load.py`**  | Lightweight utility to verify that the Hugging Face model loads and generates text correctly before running the full pipeline.                |
| **`requirements.txt`** | Lists all required Python libraries such as `torch`, `transformers`, `peft`, `trl`, etc.                                                      |
| **`qwen_weights/`**    | Contains fine-tuned LoRA adapter weights used by the verifier (`adapter_config.json`, `adapter_model.safetensors`, etc.).                     |
| **`outputs/`**         | Automatically created directory where the final results and intermediate reasoning rounds are saved.                                          |


🔗 Relation to Earlier Work

| Original File                                     | Integrated / Replaced By                         | Description                                              |
| ------------------------------------------------- | ------------------------------------------------ | -------------------------------------------------------- |
| `Rollout_generation.py`                           | `hf_rollout.py` + rollout logic in `pipeline.py` | Generation of reasoning rollouts                         |
| `generate_reasoning.py`                           | Incorporated into `pipeline.py`                  | Continuation and scoring of rollouts                     |
| `ft.py`                                           | Produces `qwen_weights/`                         | Fine-tuning script for the verifier                      |
| `bow.py`                                          | Separate baseline                                | Not part of the main loop but remains compatible         |
| `Goal_Conditioned_Decoding___Mid_term_report.pdf` | Conceptual reference                             | Original documentation for the approach implemented here |


Example: Multiple Questions


questions = [
    "Solve for x: 3x^2 - 12x + 9 = 0. Put the final answer in \\boxed{}.",
    "Differentiate f(x)=x^3+5x^2-7 and provide the result in \\boxed{}."
]

for i, q in enumerate(questions):
    cfg = Config(
        question=q,
        base_model_name="meta-llama/Llama-3.2-3B-Instruct",
        num_rollouts=2,
        rollout_len=60,
        keep_top_k=1,
        extra_tokens=60,
        max_rounds=2,
        qwen_ctrl_base="Qwen/Qwen2.5-0.5B-Instruct",
        qwen_adapter_dir=os.path.abspath('qwen_weights'),
        save_dir="./outputs",
        run_name=f"llama3_batch_{i}",
    )
    GoalConditionedPipeline(cfg).run()




