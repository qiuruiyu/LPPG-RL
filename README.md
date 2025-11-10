# LPPG-RL
Code for LPPG-RL: Lexicographically Projected Policy Gradient Reinforcement Learning with Subproblem Exploration

LPPG-RL is accepted by AAAI 2026 

## Installation 
- Recommend using python 3.8+ 
  Steps:

- Install project dependencies:

  ```bash
  pip install -r requirements.txt 
  ```

- Optional: install [**rl_plotter**](https://github.com/qiuruiyu/rl-plotter) for plotting training curves 

  ```bash
  git clone https://github.com/qiuruiyu/rl-plotter
  cd rl-plotter 
  python setup.py install  # from source
  ```

Notes: 

- If you plan to use specific solvers (e.g., SCS, OSQP, CLARABEL), ensure the `cvxpy` package is installed correctly. 

## Usage 

Main training file: `ppo_continuous_action_lexico_rewards_proj_grad.py`

2D Map Navigation training:

- Nav2D-1G (single goal):

```python
python ppo_continuous_action_lexico_rewards_proj_grad.py --env-mode single
```

- Nav2D-2G (two goals):

```python
python ppo_continuous_action_lexico_rewards_proj_grad.py --env-mode double
```

- Nav2D-2G-rev (two goals reversed):
  
```python
python ppo_continuous_action_lexico_rewards_proj_grad.py --env-mode double_reverse`
```

- Nav2D-Multi (randomly generated multiple goals; used for Dykstra runtime comparison)
  
```python
python ppo_continuous_action_lexico_rewards_proj_grad.py --env-mode multi --num-goals [NUM_GOALS] --optimize-method [dykstra | CLARAEL | SCS | OSQP]
```

Common optional arguments:
`--seed`: random seed
`--total-timesteps`: total training steps
`--device`: cpu or cuda
`--optimize-method`: solver for projection (see above)

## Logging 

Support:

- tensorboard (automatically recorded)
- Wandb  (add `--track`)
- rl-plotter (add `--plot-logger`), rewards for all subtasks will be recorded in the .csv file as `[r0, r1, r2, ...]`

