# Scalpel and Brush

Research code accompanying **“Scalpel and Brush: Pruning and Targeted Weight Editing of a Small Language Model by a Single LLM Agent.”**

The study asks a single LLM agent to modify `Qwen2.5-Math-1.5B-Instruct` in three ways: sparse targeted weight editing (the *brush*), structured MLP-neuron pruning (the *scalpel*), and layer removal followed by repair. Experiments cover synthetic ordinary differential equation solving and seven-class emotion classification on GoEmotions.

## Repository contents

- `common/` — shared generation, scoring, prompt, and metric code.
- `cls/` — emotion-classification evaluation utilities.
- `scripts/` — data preparation, baselines, controls, and analysis scripts.
- `eval_edit.py` — evaluates sparse weight edits.
- `eval_prune.py` — evaluates MLP-neuron pruning masks.
- `eval_layers.py` — evaluates layer removal and optional repair.
- `eval_cls_edit.py` — evaluates edits on the classification task.

## Installation

Python 3.10 or later is recommended. Create a virtual environment, install a PyTorch build compatible with your CUDA version, and then install the remaining dependencies:

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux or macOS
# source .venv/bin/activate

# Install PyTorch first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

The dependency file is intentionally unpinned because the original experiments used a local research environment. Exact package versions, hardware, and decoding settings can affect numerical results.

## Running the evaluators

Run commands from the repository root. For example:

```bash
python eval_edit.py agent/edits/<edit-file>.safetensors --note "description of the hypothesis"
python eval_prune.py agent/prunes/<mask-file>.json --note "description of the mask"
python eval_layers.py agent/edits/<layer-edit-file>.json --note "description of the variant"
```

The ODE evaluators use a development split and share an evaluation-call budget recorded in `runs/eval_log.jsonl`. Read each evaluator's module docstring and command-line help before use:

```bash
python eval_edit.py --help
python eval_prune.py --help
python eval_layers.py --help
```

## Citation

If you use this code, please cite the associated paper. A BibTeX entry and permanent publication link will be added when they become available.

## License

No license has been selected yet. Until the copyright holders add one, all rights are reserved and the code should not be assumed to be available for reuse or redistribution.
