# Improving LLM Reasoning via Goal-Conditioned Search

An AI research framework for enhancing Large Language Model (LLM) reasoning through multi-rollout generation, goal-conditioned verification, search-based candidate selection, and iterative refinement.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![LLM](https://img.shields.io/badge/LLM-Reasoning-blue?style=for-the-badge)
![LoRA](https://img.shields.io/badge/Fine--Tuning-LoRA-green?style=for-the-badge)
![vLLM](https://img.shields.io/badge/Inference-vLLM-purple?style=for-the-badge)

## Overview

Large Language Models often struggle with complex multi-step reasoning tasks, particularly mathematical problems where early reasoning errors can propagate throughout the solution.

This project explores an inference-time optimization framework that generates multiple reasoning trajectories, evaluates their likelihood of success, and selectively continues the most promising candidates.

Unlike conventional single-response generation, the framework combines learned verification with search-based reasoning to explore diverse solution strategies while managing computational resources.

The primary objective is to investigate improvements in reasoning reliability, candidate selection, and inference efficiency.

## Key Features

- Multi-rollout generation with configurable sampling parameters
- Goal-conditioned evaluation of intermediate reasoning trajectories
- Confidence-based candidate ranking
- Top-K search and candidate pruning
- Best-of-N voting-based verification
- Iterative reasoning continuation
- Configurable token and iteration budgets
- Automatic final answer detection
- LoRA-based verifier integration
- Hugging Face model integration
- Experimental vLLM inference
- Reinforcement learning experiments using PPO
- Structured JSON output and reasoning history

## System Architecture

```mermaid
flowchart TD
    A[Input Question] --> B[LLM Rollout Generation]
    B --> C[Multiple Reasoning Trajectories]
    C --> D[Goal-Conditioned Verifier]
    D --> E[Confidence Scoring or Voting]
    E --> F[Rank Reasoning Candidates]
    F --> G{Stopping Condition Met?}
    G -->|No| H[Select Top-K Candidates]
    H --> I[Prune Low-Quality Paths]
    H --> J[Continue Selected Rollouts]
    J --> D
    G -->|Yes| K[Select Best Candidate]
    K --> L[Final Answer and JSON Output]
```

## Reasoning Methodology

### 1. Multi-Rollout Generation

The generator produces multiple independent reasoning trajectories for a given input question.

Configurable sampling parameters encourage diversity across reasoning candidates, allowing the model to explore alternative solution strategies.

The generation process supports:

- Configurable rollout counts
- Token generation budgets
- Temperature-based sampling
- Top-p sampling
- Continuation of existing reasoning trajectories

### 2. Goal-Conditioned Verification

A Qwen-based verifier evaluates intermediate reasoning trajectories and estimates their likelihood of producing a correct final answer.

The verifier integrates a fine-tuned LoRA adapter and supports binary Yes/No predictions.

These predictions provide signals for ranking and selecting reasoning candidates.

### 3. Candidate Selection

Reasoning candidates are ranked using confidence scores or repeated verifier predictions.

The highest-ranked candidates are retained for further exploration, while lower-ranked trajectories are discarded.

This approach is designed to reduce unnecessary computation by concentrating generation resources on promising reasoning paths.

### 4. Iterative Refinement

Selected reasoning candidates are extended by generating additional tokens.

The generation, verification, and selection process repeats until a final answer is detected or the configured iteration budget is exhausted.

### 5. Result Generation

The framework returns the selected reasoning candidate along with evaluation information, stopping conditions, and reasoning history.

Results are stored in structured JSON files for subsequent analysis.

## Pipeline Implementations

### Confidence-Based Goal-Conditioned Search

Location: `goal_conditioned_pipeline/`

This pipeline evaluates reasoning trajectories using Yes/No token probabilities from the verifier.

Candidate confidence is calculated as:

```text
Confidence = P(Yes) - P(No)
```

The highest-scoring candidates are retained for iterative continuation.

Core capabilities:

- Probability-based verification
- Confidence ranking
- Top-K candidate selection
- Iterative rollout continuation
- Boxed-answer detection
- Structured result storage

### Best-of-N Voting-Based Search

Location: `goal_conditioned_pipeline_bestofN/`

This implementation evaluates reasoning candidates through repeated verifier predictions.

Candidates are ranked according to their positive vote counts and selected for subsequent reasoning rounds.

Core capabilities:

- Repeated Yes/No verification
- Majority-based voting
- Configurable voting thresholds
- Top-K candidate selection
- Iterative reasoning continuation
- Round-level result autosaving

### vLLM Inference Experiments

Location: `vLLM/`

Experimental implementations explore efficient model serving, rollout generation, and verifier integration using vLLM.

These components investigate alternative approaches to optimizing inference performance.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Model Integration | Hugging Face Transformers |
| Parameter-Efficient Fine-Tuning | PEFT, LoRA |
| Generator Models | Llama, Qwen |
| Verifier Model | Qwen2.5-0.5B-Instruct |
| Search Algorithms | Top-K Search, Best-of-N |
| Inference Optimization | vLLM |
| Local Inference Experiments | Ollama, llama.cpp |
| Reinforcement Learning | TRL, PPO |
| Data Management | JSON, JSONL |
| Experimentation | Jupyter Notebook |
| Version Control | Git, GitHub |

## Repository Structure

```text
Improving-LLM-Reasoning-via-Goal-Conditioned-Search/
│
├── goal_conditioned_pipeline/
│   ├── hf_rollout.py
│   ├── pipeline.py
│   ├── qwen_scorer.py
│   ├── run_pipeline.py
│   ├── test_hf_load.py
│   ├── requirements.txt
│   ├── Readme.md
│   └── ouputs/
│
├── goal_conditioned_pipeline_bestofN/
│   ├── hf_rollout.py
│   ├── pipeline.py
│   ├── qwen_scorer.py
│   ├── qwen_voter.py
│   ├── run_pipeline.py
│   ├── test_hf_load.py
│   └── requirements.txt
│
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
│
├── vLLM/
│   ├── vllm_pipeline.py
│   ├── vllm_rollout.py
│   └── vllm_scorer.py
│
├── hf_rollout.py
├── qwen_scorer.py
├── test_pipeline.py
├── test_pipeline_optimized.py
├── .gitignore
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.10 or later
- Git
- Access to the required Hugging Face models
- Compatible fine-tuned LoRA adapter
- Sufficient RAM and storage for model weights
- CUDA-compatible GPU recommended for larger workloads

Hardware requirements vary depending on the selected model and inference configuration.

### 1. Clone the Repository

Copy the repository URL from GitHub and execute:

```bash
git clone <repository-url>
cd Improving-LLM-Reasoning-via-Goal-Conditioned-Search
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment.

**Windows:**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux or macOS:**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

Install the primary pipeline dependencies:

```bash
pip install -r goal_conditioned_pipeline/requirements.txt
```

For the voting-based implementation:

```bash
pip install -r goal_conditioned_pipeline_bestofN/requirements.txt
```

For additional training and experimentation:

```bash
pip install -r python_files/requirements.txt
```

Individual experiments may require additional environment configuration.

### 4. Configure Model Weights

The main pipeline examples use the following models.

**Generator Model**

```text
meta-llama/Llama-3.2-3B-Instruct
```

**Verifier Model**

```text
Qwen/Qwen2.5-0.5B-Instruct
```

The verifier requires a compatible fine-tuned LoRA adapter.

Place the adapter files inside the `qwen_weights` directory of the pipeline being executed.

```text
goal_conditioned_pipeline/
└── qwen_weights/
    ├── adapter_config.json
    └── adapter_model.safetensors
```

Fine-tuned adapter weights are not included in this repository and must be provided separately.

Access to gated Hugging Face models may require authentication and acceptance of the applicable model license.

## Running the Project

### Confidence-Based Reasoning Pipeline

From the repository root:

```bash
cd goal_conditioned_pipeline
python run_pipeline.py
```

This implementation demonstrates confidence-based verification and iterative reasoning continuation.

### Best-of-N Reasoning Pipeline

From the repository root:

```bash
cd goal_conditioned_pipeline_bestofN
python run_pipeline.py
```

This implementation demonstrates repeated verifier predictions and voting-based candidate selection.

### Additional Experiments

The repository includes additional standalone experiments for:

- Hugging Face model loading
- Rollout generation
- Reasoning pipeline optimization
- Value model fine-tuning
- Reinforcement learning
- vLLM-based inference

These experimental scripts may require additional dependencies, model weights, or configuration changes.

## Configuration Parameters

The reasoning pipeline can be customized through the configuration defined in `run_pipeline.py` and `pipeline.py`.

| Parameter | Description |
|---|---|
| `question` | Input question or reasoning task |
| `base_model_name` | Generator model identifier |
| `num_rollouts` | Number of generated reasoning candidates |
| `rollout_len` | Initial generation token budget |
| `temperature` | Controls generation randomness |
| `top_p` | Nucleus sampling parameter |
| `keep_top_k` | Number of retained candidates |
| `extra_tokens` | Continuation token budget |
| `max_rounds` | Maximum refinement rounds |
| `qwen_ctrl_base` | Verifier model identifier |
| `qwen_adapter_dir` | Local LoRA adapter directory |
| `save_dir` | Output directory |
| `run_name` | Experiment identifier |

### Voting Configuration

| Parameter | Description |
|---|---|
| `num_votes` | Number of verifier predictions |
| `vote_threshold` | Positive vote threshold |
| `vote_temperature` | Voting temperature configuration |
| `vote_top_p` | Voting sampling configuration |

## Example Reasoning Workflow

### Input Question

```text
Solve for x:

3x² - 12x + 9 = 0
```

### Candidate Generation

The framework explores multiple potential reasoning strategies:

- Factoring
- Quadratic formula
- Completing the square

Each reasoning trajectory is evaluated independently.

Promising candidates are selected for additional generation when necessary.

### Illustrative Reasoning Output

```json
{
  "question": "Solve 3x^2 - 12x + 9 = 0",
  "best": {
    "rollout_id": "r0_0",
    "p_yes": 0.85,
    "p_no": 0.15,
    "confidence": 0.70,
    "text": "Factor the equation into 3(x-1)(x-3) = 0."
  },
  "reason": "Final answer detected",
  "history": []
}
```

### Expected Mathematical Answer

```text
x = 1 or x = 3
```

The example and confidence values are illustrative and do not represent measured benchmark results.

## Value Model Training

The repository includes experimental components for developing and fine-tuning reasoning verification models.

The general training workflow consists of:

1. Preparing mathematical reasoning datasets.
2. Generating intermediate reasoning trajectories.
3. Annotating reasoning candidates with success predictions.
4. Fine-tuning a language model using parameter-efficient techniques.
5. Evaluating the verifier.
6. Integrating the trained adapter into the reasoning pipeline.

The training experiments explore Hugging Face Transformers, PEFT, LoRA, and reinforcement learning techniques.

## Research Objectives

- Investigate inference-time reasoning optimization.
- Explore diverse mathematical reasoning trajectories.
- Evaluate intermediate reasoning quality.
- Compare confidence-based and voting-based candidate selection.
- Investigate selective continuation of promising reasoning paths.
- Reduce unnecessary token generation through candidate pruning.
- Explore learned verification and parameter-efficient fine-tuning.
- Investigate efficient inference using alternative model-serving frameworks.

## Evaluation Metrics

The framework supports experimentation with the following evaluation metrics:

| Metric | Description |
|---|---|
| Answer Accuracy | Correctness of generated final answers |
| Token Consumption | Computational cost of reasoning generation |
| Inference Latency | Time required to complete reasoning |
| Verifier Accuracy | Quality of intermediate reasoning assessments |
| Rollout Success Rate | Proportion of successful reasoning trajectories |
| Search Efficiency | Effectiveness of candidate selection and pruning |

Experimental JSON outputs are included in the repository.

Comprehensive benchmark comparisons are required to establish improvements over baseline generation methods.

## Current Limitations

- Fine-tuned verifier adapter weights must be provided separately.
- Some experimental scripts require additional configuration.
- Final answer detection relies on formatting heuristics.
- Verifier confidence does not guarantee answer correctness.
- Model inference requirements depend on available hardware.
- Comprehensive benchmark results are not included.

## Future Improvements

- [ ] Conduct systematic benchmark evaluations
- [ ] Compare reasoning accuracy across search strategies
- [ ] Improve final answer verification
- [ ] Optimize token consumption and inference latency
- [ ] Expand support for additional language models
- [ ] Improve GPU memory utilization
- [ ] Add automated evaluation and testing
- [ ] Support distributed rollout generation
- [ ] Develop an interactive reasoning interface
- [ ] Explore multimodal reasoning

## Research References

- [Value-Guided Search](https://arxiv.org/abs/2505.17373)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [Hugging Face PEFT](https://huggingface.co/docs/peft)
- [PyTorch](https://pytorch.org/)
- [vLLM](https://github.com/vllm-project/vllm)
- [Hugging Face TRL](https://huggingface.co/docs/trl)

## License

The original project documentation references the MIT License.
Redistribution is subject to applicable licensing and copyright permissions.

---

**Artificial Intelligence · Large Language Models · Natural Language Processing · Inference-Time Optimization · Deep Learning**