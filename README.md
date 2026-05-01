# Sales RL Agent

This repository contains a script-driven implementation of a risk-sensitive distributional actor-critic for sales dialogue control. It includes the synthetic simulator, training and evaluation scripts, inference utilities, benchmark tooling, and paper assets.

The project is intentionally separated from the presentation repo. The nested `bantr-presentation/` directory is ignored here and remains its own GitHub repository.

## What is in this repo

- `sales_rl_core.py`: simulator, models, training loops, evaluation, plotting, checkpoint helpers
- `train_sales_rl_agent.py`: train scalar or distributional controllers and save checkpoints
- `use_sales_rl_agent.py`: load a checkpoint, score a manual state, or run simulator test rollouts
- `run_sales_benchmark.py`: run a CPU-friendly benchmark and export metrics/figures
- `generate_architecture_figure.py`: regenerate the architecture figure used in the paper
- `paper.tex`: paper source
- `sample_state.json`: example state for inference
- `artifacts/`: training histories and metrics JSON outputs
- `figures/`: generated plots and paper figures

## Quickstart

### 1) Install dependencies

CPU setup:

```bash
python -m pip install --upgrade pip
python -m pip install torch
python -m pip install -r requirements.txt
```

NVIDIA A100 setup (CUDA 12.8 wheels):

```bash
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision torchaudio
python -m pip install -r requirements.txt
```

### 2) Train a model

Train distributional A2C:

```bash
python train_sales_rl_agent.py \
  --algorithm distributional_a2c \
  --device cuda \
  --batch-envs 256 \
  --hidden-dim 256 \
  --total-updates 480 \
  --evaluate-episodes 512
```

Train both scalar and distributional baselines:

```bash
python train_sales_rl_agent.py \
  --algorithm both \
  --device cuda \
  --batch-envs 256 \
  --hidden-dim 256 \
  --total-updates 480 \
  --evaluate-episodes 512
```

### 3) Run inference or simulator tests

Score one manual state:

```bash
python use_sales_rl_agent.py \
  --checkpoint checkpoints/distributional_a2c.pt \
  --device cuda \
  --state-file sample_state.json
```

Run greedy simulator rollouts:

```bash
python use_sales_rl_agent.py \
  --checkpoint checkpoints/distributional_a2c.pt \
  --device cuda \
  --simulate-episodes 5
```

## Reproduce benchmark and paper assets

```bash
python run_sales_benchmark.py
python generate_architecture_figure.py
pdflatex -interaction=nonstopmode -halt-on-error paper.tex
pdflatex -interaction=nonstopmode -halt-on-error paper.tex
```

## Output locations

- `checkpoints/`: saved model checkpoints such as `distributional_a2c.pt`
- `artifacts/`: metrics and history JSON files (for example `metrics.json` and `*_history.json`)
- `figures/`: generated comparison and tail-risk plots

## Useful notes

- Use `--device auto` to let scripts choose CPU/GPU automatically.
- `run_sales_benchmark.py` is configured for CPU-friendly defaults.
- For Windows PowerShell, run multiline commands as one line or use the backtick continuation character.
