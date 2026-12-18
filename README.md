# Scalpel and Brush

Research code and paper materials for **“Scalpel and Brush: Pruning and Targeted Weight Editing of a Small Language Model by a Single LLM Agent.”**

The study asks a single LLM agent to modify `Qwen2.5-Math-1.5B-Instruct` in three ways: sparse targeted weight editing (the *brush*), structured MLP-neuron pruning (the *scalpel*), and layer removal followed by repair. Experiments cover synthetic ordinary differential equation solving and seven-class emotion classification on GoEmotions.

![Agent workflow](article/fig/agent_scheme_en.png)

## Repository contents

- `common/` — shared generation, scoring, prompt, and metric code.
- `cls/` — emotion-classification evaluation utilities.
- `scripts/` — data preparation, baselines, controls, and analysis scripts.
- `eval_edit.py` — evaluates sparse weight edits.
- `eval_prune.py` — evaluates MLP-neuron pruning masks.
- `eval_layers.py` — evaluates layer removal and optional repair.
- `eval_cls_edit.py` — evaluates edits on the classification task.
- `article/article_en.md` — English manuscript source.
- `article/fig/` — paper figures and their source scripts.

Model checkpoints, datasets, generated results, agent logs, candidate edits, and intermediate artifacts are not distributed in this repository.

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

## Required local files

The scripts expect files that are not included here:

- `models/Qwen2.5-Math-1.5B-Instruct/` — model and tokenizer files obtained from the model publisher under its license and access conditions.
- `data_norm/` — normalized ODE data, including the development split used by the main evaluator.
- `data_cls/` — emotion-classification data and split files.
- `runs/` — baseline summaries and evaluation logs used by some evaluators.
- `agent/edits/` and `agent/prunes/` — candidate edits and pruning masks produced during experiments.

Some analysis scripts also expect experiment-specific inputs in local `archive/`, `ours/`, or related directories. These paths are excluded by `.gitignore`. Review a script's module docstring and path constants before running it. Do not commit private data, credentials, licensed model files, or generated checkpoints.

## Running the evaluators

Run commands from the repository root after placing the required local inputs at the paths above. For example:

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

These entry points evaluate prepared candidates; they do not by themselves reproduce the complete agent trajectory or every table in the paper.

## Reproducibility scope

This release provides the research code, English manuscript source, and publication figures. It does not provide a turnkey reproduction package because the model, data splits, experiment logs, and generated artifacts are not bundled. The manuscript documents the experimental protocol, controls, evaluation budget, and reported results.

## Paper

The English manuscript is available at [`article/article_en.md`](article/article_en.md). Figure sources are in [`article/fig/`](article/fig/).

## Citation

If you use this code, please cite the associated paper. A BibTeX entry and permanent publication link will be added when they become available.

## License

No license has been selected yet. Until the copyright holders add one, all rights are reserved and the code should not be assumed to be available for reuse or redistribution.
