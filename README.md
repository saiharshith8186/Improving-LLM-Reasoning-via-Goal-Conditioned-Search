# Improving LLM Reasoning via Goal-Conditioned Search

A Python-based AI research framework exploring inference-time reasoning optimization through multi-rollout generation, learned verification, Top-K candidate selection, and iterative refinement.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![LoRA](https://img.shields.io/badge/Fine--Tuning-LoRA-green?style=for-the-badge)
![vLLM](https://img.shields.io/badge/Inference-vLLM-purple?style=for-the-badge)

## 🎯 Overview

Large language models can struggle with multi-step reasoning when early errors propagate through a solution. This framework explores an alternative to single-response generation: generate multiple reasoning trajectories, evaluate their potential for success, and allocate additional generation to promising candidates.

The objective is to investigate reasoning reliability and computational efficiency through inference-time search and goal-conditioned evaluation.

## 🚀 Key Features

- Configurable multi-rollout generation and sampling budgets
- Qwen-based reasoning verification with LoRA adapters
- Confidence-based ranking and Top-K selection
- Best-of-N voting-based verification
- Iterative continuation and candidate pruning
- Formatting-based final answer detection
- Structured JSON results and round-level autosaving in the voting pipeline
- Experimental fine-tuning, reinforcement learning and vLLM inference

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Input Question] --> B[Generate Multiple Rollouts]
    B --> C[Goal-Conditioned Verifier]
    C --> D[Confidence Scoring or Voting]
    D --> E[Rank Candidates]
    E --> F{Stopping Condition Met?}
    F -->|No| G[Retain Top-K Candidates]
    G --> H[Continue Selected Rollouts]
    H --> C
    F -->|Yes| I[Select Reasoning Candidate]
    I --> J[Save Results and History as JSON]
```

## 🔍 Reasoning Methodology

1. **Generate:** Sample independent reasoning trajectories using configurable temperature, top-p and token budgets.
2. **Verify:** Evaluate each partial trajectory against the input question using a Qwen-based verifier.
3. **Select:** Rank candidates using confidence scores or repeated Yes/No predictions.
4. **Refine:** Extend selected candidates and repeat evaluation until a stopping condition is met.
5. **Store:** Save the selected trajectory, stopping reason and reasoning history in JSON format.

## ⚙️ Pipeline Implementations

### Confidence-Based Search

Located in `goal_conditioned_pipeline/`.

The verifier estimates Yes and No token probabilities. Candidates are ranked using:

```text
Confidence = P(Yes) - P(No)
```

The pipeline continues the highest-ranked candidates, checks for boxed-answer formatting and returns the best available candidate when the round budget is exhausted.

### Voting-Based Search

Located in `goal_conditioned_pipeline_bestofN/`.

This implementation uses repeated Yes/No predictions, ranking candidates by positive vote count and then reasoning length. A configurable threshold guides candidate selection, with a fallback when no candidate passes. Results are autosaved after each round.

A detected `####` final-answer marker receives positive votes directly. Answer markers and verifier scores are search heuristics, not independent proof of correctness.

### vLLM Experiments

Located in `vLLM/`. Experimental scripts explore model serving, rollout generation and verifier integration using vLLM.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | PyTorch |
| Model Integration | Hugging Face Transformers |
| Fine-Tuning | PEFT, LoRA |
| Generator Models | Llama, Qwen |
| Verifier | Qwen2.5-0.5B-Instruct |
| Search | Top-K, Best-of-N |
| Inference Experiments | Ollama, vLLM |
| Reinforcement Learning Experiments | PPO |
| Data Storage | JSON, JSONL |
| Experimentation | Jupyter Notebook |

## 📂 Repository Structure

```text
Improving-LLM-Reasoning-via-Goal-Conditioned-Search/
├── goal_conditioned_pipeline/
│   ├── hf_rollout.py
│   ├── pipeline.py
│   ├── qwen_scorer.py
│   ├── run_pipeline.py
│   ├── test_hf_load.py
│   ├── requirements.txt
│   ├── Readme.md
│   └── ouputs/
├── goal_conditioned_pipeline_bestofN/
│   ├── hf_rollout.py
│   ├── pipeline.py
│   ├── qwen_scorer.py
│   ├── qwen_voter.py
│   ├── run_pipeline.py
│   ├── test_hf_load.py
│   └── requirements.txt
├── python_files/
│   ├── Rollout_generation.py
│   ├── generate_reasoning.py
│   ├── ft.py
│   ├── bow.py
│   ├── pipeline.ipynb
│   ├── requirements.txt
│   └── rl/
│       ├── ppo_r1.py
│       └── rl_proper.py
├── vLLM/
│   ├── vllm_pipeline.py
│   ├── vllm_rollout.py
│   └── vllm_scorer.py
├── hf_rollout.py
├── qwen_scorer.py
├── test_pipeline.py
├── test_pipeline_optimized.py
├── .gitignore
└── README.md
```

## 📦 Getting Started

### Prerequisites

- Python 3.10 or later and Git
- Access to the selected Hugging Face models
- Compatible fine-tuned Qwen LoRA adapter
- Sufficient RAM and storage for model weights
- GPU recommended for larger workloads; the voting pipeline currently specifies CPU execution

### 1. Clone the Repository

```bash
git clone https://github.com/saiharshith8186/Improving-LLM-Reasoning-via-Goal-Conditioned-Search.git
cd Improving-LLM-Reasoning-via-Goal-Conditioned-Search
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

For the confidence-based pipeline:

```bash
pip install -r goal_conditioned_pipeline/requirements.txt
```

For the voting-based pipeline:

```bash
pip install -r goal_conditioned_pipeline_bestofN/requirements.txt
```

Additional training and experimental dependencies are listed in `python_files/requirements.txt`.

### 4. Configure Model Weights

The example runners use:

| Role | Model |
|---|---|
| Generator | `meta-llama/Llama-3.2-3B-Instruct` |
| Verifier | `Qwen/Qwen2.5-0.5B-Instruct` |

Place a compatible trained LoRA adapter in `qwen_weights/` inside the pipeline directory being executed. The adapter configuration and weights must be supplied separately; they are not included in the source archive. Gated models may require Hugging Face authentication and acceptance of model terms.

## ▶️ Usage

### Confidence-Based Pipeline

From the repository root:

```bash
cd goal_conditioned_pipeline
python run_pipeline.py
```

### Voting-Based Pipeline

From the repository root:

```bash
cd goal_conditioned_pipeline_bestofN
python run_pipeline.py
```

Both runners write results to their local `outputs/` directory. Existing experimental outputs are stored in `goal_conditioned_pipeline/ouputs/` (the directory name in the source archive).

## 🔧 Configuration

Modify the `Config` settings in `run_pipeline.py` or `pipeline.py`.

| Parameter | Description |
|---|---|
| `question` | Input reasoning task |
| `base_model_name` | Generator model identifier |
| `num_rollouts` | Number of generated candidates per expansion |
| `rollout_len` | Initial token budget |
| `temperature` | Sampling randomness |
| `top_p` | Nucleus sampling parameter |
| `keep_top_k` | Number of retained candidates |
| `extra_tokens` | Continuation token budget |
| `max_rounds` | Maximum continuation rounds |
| `qwen_ctrl_base` | Verifier model identifier |
| `qwen_adapter_dir` | Local adapter path |
| `save_dir` | Result directory |
| `run_name` | Experiment identifier |

The voting implementation also exposes `num_votes`, `vote_threshold` and `vote_top_p`. Its current temperature schedule contains four entries, so use at most four votes unless modifying the voter implementation.

## 📖 Example Reasoning Workflow

**Input:** Solve for x: 3x² − 12x + 9 = 0.

Possible reasoning trajectories include factoring, completing the square and using the quadratic formula. The framework evaluates generated candidates and selectively continues promising paths.

Illustrative confidence-based output:

```json
{
  "question": "Solve 3x^2 - 12x + 9 = 0",
  "best": {
    "rollout_id": "r0_0",
    "p_yes": 0.85,
    "p_no": 0.15,
    "confidence": 0.70,
    "text": "Factor into 3(x-1)(x-3) = 0."
  },
  "reason": "Example stopping condition",
  "history": []
}
```

**Expected mathematical answer:** x = 1 or x = 3.

The example probabilities are illustrative, not measured benchmark results.

## 🧠 Model Training and Experimentation

The `python_files/` directory contains scripts and a notebook for exploring reasoning generation, verifier training, parameter-efficient fine-tuning and PPO-based reinforcement learning. Individual experiments may require additional dependencies and configuration.

## 📊 Evaluation

The repository includes experimental JSON outputs. The following metrics provide a basis for comparing reasoning strategies:

| Metric | Purpose |
|---|---|
| Answer accuracy | Measure final answer correctness |
| Token consumption | Compare generation cost |
| Inference latency | Measure execution time |
| Verifier accuracy | Evaluate intermediate assessments |
| Search efficiency | Compare candidate selection strategies |

These are evaluation objectives rather than claims of measured improvements over a baseline.

---

## 🤝 Contributing

Suggestions and improvements are welcome.

1. Fork the repository.
2. Create a feature branch (`git checkout -b feature/new-feature`).
3. Commit your changes (`git commit -m "Add new feature"`).
4. Push the branch (`git push origin feature/new-feature`).
5. Open a pull request.

---

## 📚 Research References

- [Value-Guided Search](https://arxiv.org/abs/2505.17373)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [Hugging Face PEFT](https://huggingface.co/docs/peft)
- [PyTorch](https://pytorch.org/)
- [vLLM](https://github.com/vllm-project/vllm)
- [Hugging Face TRL](https://huggingface.co/docs/trl)

## 📊 Datasets

Research resources referenced in the project documentation:

- VGS-AI/OpenR1-VM
- GSM8K
- MATH

---

## 📌 Project Repository

[Improving LLM Reasoning via Goal-Conditioned Search](https://github.com/saiharshith8186/Improving-LLM-Reasoning-via-Goal-Conditioned-Search)

---

⭐ **If you find this project useful, consider giving it a star!**

**Artificial Intelligence · Large Language Models · Deep Learning · Natural Language Processing · Inference-Time Optimization**
