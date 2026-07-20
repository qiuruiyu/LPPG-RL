# LPPG-RL

Code for **LPPG-RL: Lexicographically Projected Policy Gradient Reinforcement Learning with Subproblem Exploration**

LPPG-RL is accepted by AAAI 2026

## Installation

Requires **Python 3.10** (dependency versions are pinned to match the original experiment environment).

### With [uv](https://docs.astral.sh/uv/) (recommended)

```bash
uv sync
```

This creates a virtual environment and installs the exact locked dependency versions in one step.

To also install [rl-plotter](https://github.com/qiuruiyu/rl-plotter) for plotting training curves:

```bash
uv sync --extra plot
```

### With pip

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
# Optional, for plotting training curves:
pip install "rl-plotter @ git+https://github.com/qiuruiyu/rl-plotter"
```

Notes:

- If you plan to use specific solvers (e.g., SCS, OSQP, CLARABEL) for the projection step, they are already pinned and installed with the dependencies above.

## Usage

Main training file: `ppo_continuous_action_lexico_rewards_proj_grad.py`

With uv, prefix commands with `uv run`; with pip, activate the virtual environment first and use plain `python`.

2D Map Navigation training:

- Nav2D-1G (single goal):

```bash
uv run python ppo_continuous_action_lexico_rewards_proj_grad.py --env-mode single
```

- Nav2D-2G (two goals):

```bash
uv run python ppo_continuous_action_lexico_rewards_proj_grad.py --env-mode double
```

- Nav2D-2G-rev (two goals reversed):

```bash
uv run python ppo_continuous_action_lexico_rewards_proj_grad.py --env-mode double_reverse
```

- Nav2D-Multi (randomly generated multiple goals; used for Dykstra runtime comparison):

```bash
uv run python ppo_continuous_action_lexico_rewards_proj_grad.py --env-mode multi --num-goals [NUM_GOALS] --optimize-method [dykstra | CLARABEL | SCS | OSQP]
```

Common optional arguments:

- `--seed`: random seed
- `--total-timesteps`: total training steps
- `--cuda`: enable CUDA (default true; falls back to CPU if unavailable)
- `--optimize-method`: solver for the gradient projection (see above)

## Logging

Support:

- tensorboard (automatically recorded to `runs_lexi/`)
- Wandb (add `--track`)
- rl-plotter (add `--plot-logger`; requires the `plot` extra), rewards for all subtasks will be recorded in the .csv file as `[score_0, score_1, score_2, ...]` columns

## Project layout

```
├── ppo_continuous_action_lexico_rewards_proj_grad.py   # main training script
├── lppg_rl/
│   └── utils.py          # vectorized episode statistics, Dykstra projection
└── nav2d/                # 2D navigation environments (gymnasium API)
    ├── assets/           # geometric elements, maps, reward regions
    └── envs/
```
