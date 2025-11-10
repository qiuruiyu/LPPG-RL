# LPPG-RL
Code for LPPG-RL: Lexicographically Projected Policy Gradient Reinforcement Learning with Subproblem Exploration

LPPG-RL is accepted by AAAI 2026 

# Usage 
Training in 2D Map Navigation 
- Nav2D-1G condition:
`python ppo_continuous_action_lexico_rewards_proj_grad.py --env-mode single`
- Nav2D-2G condition:
`python ppo_continuous_action_lexico_rewards_proj_grad.py --env-mode double`
- Nav2D-2G-rev condition:
`python ppo_continuous_action_lexico_rewards_proj_grad.py --env-mode double_reverse`
- Nav2D Multiple Goal condition (Randomly Generate Goals) (for Dykstra's projection running time comparison):
`python ppo_continuous_action_lexico_rewards_proj_grad.py --env-mode multi --num-goals [NUM_GOALS] --optimize-method [dykstra | CLARAEL | SCS | OSQP]`

# Logging 
support wandb, tensorboard, and rl_plotter[!https://github.com/qiuruiyu/rl-plotter]
