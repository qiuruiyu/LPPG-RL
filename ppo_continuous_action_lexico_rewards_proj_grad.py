import argparse
import os
import random
import time

import gymnasium as gym
import numpy as np
from rich import print
import cvxpy as cp
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.normal import Normal
from torch.utils.tensorboard import SummaryWriter

from lppg_rl.utils import RecordEpisodeVectorizedStatistics, SyncVectorRewardsEnv, sop_dykstra
from nav2d.envs import envs_gymnasium


def strtobool(val):
    """Convert a string representation of truth to True or False (distutils replacement)."""
    val = str(val).lower()
    if val in ("y", "yes", "t", "true", "on", "1"):
        return True
    if val in ("n", "no", "f", "false", "off", "0"):
        return False
    raise ValueError(f"invalid truth value {val!r}")


def parse_args():
    # fmt: off
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-name", type=str, default=os.path.basename(__file__).rstrip(".py"),
        help="the name of this experiment")
    parser.add_argument("--seed", type=int, default=1234,
        help="seed of the experiment")
    parser.add_argument("--torch-deterministic", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True,
        help="if toggled, `torch.backends.cudnn.deterministic=False`")
    parser.add_argument("--cuda", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True,
        help="if toggled, cuda will be enabled by default")
    parser.add_argument("--track", type=lambda x: bool(strtobool(x)), default=False, nargs="?", const=True,
        help="if toggled, this experiment will be tracked with Weights and Biases")
    parser.add_argument("--wandb-project-name", type=str, default="None",
        help="the wandb's project name")
    parser.add_argument("--wandb-entity", type=str, default=None,
        help="the entity (team) of wandb's project")
    parser.add_argument("--capture-video", type=lambda x: bool(strtobool(x)), default=False, nargs="?", const=True,
        help="whether to capture videos of the agent performances (check out `videos` folder)")
    parser.add_argument('--save-model', type=lambda x: bool(strtobool(x)), default=False, nargs="?", const=True,
        help="whether to save model during the training process")
    parser.add_argument('--save-best-model', type=lambda x: bool(strtobool(x)), default=False, nargs="?", const=True,
        help="whether to save best model during the training process")
    parser.add_argument('--save-interval', type=int, default=100,
        help="save model weights every n num_update")
    parser.add_argument('--plot-logger', type=lambda x: bool(strtobool(x)), default=False, nargs="?", const=True,
        help="whether to use logger to plot the training process")
    parser.add_argument('--optimize-method', type=str, default='dykstra',
        help="the method to optimize the policy gradient")
    parser.add_argument('--env-mode', type=str, default='single',
        help="the mode of the environment")
    parser.add_argument('--num-goals', type=int, default=1,
        help="the number of goals")

    # Algorithm specific arguments
    parser.add_argument("--env-id", type=str, default="HalfCheetah-v4",
        help="the id of the environment")
    parser.add_argument("--total-timesteps", type=int, default=10000000,
        help="total timesteps of the experiments")
    parser.add_argument("--learning-rate", type=float, default=1e-4,   
        help="the learning rate of the optimizer")
    parser.add_argument("--num-envs", type=int, default=1,
        help="the number of parallel game environments")
    parser.add_argument("--num-steps", type=int, default=2048,
        help="the number of steps to run in each environment per policy rollout")
    parser.add_argument("--anneal-lr", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True,
        help="Toggle learning rate annealing for policy and value networks")
    parser.add_argument("--gamma", type=float, default=0.99,
        help="the discount factor gamma")
    parser.add_argument("--gae-lambda", type=float, default=0.95,
        help="the lambda for the general advantage estimation")
    parser.add_argument("--num-minibatches", type=int, default=32,
        help="the number of mini-batches")
    parser.add_argument("--update-epochs", type=int, default=10,
        help="the K epochs to update the policy")
    parser.add_argument("--norm-adv", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True,
        help="Toggles advantages normalization")
    parser.add_argument("--clip-coef", type=float, default=0.2,
        help="the surrogate clipping coefficient")
    parser.add_argument("--clip-vloss", type=lambda x: bool(strtobool(x)), default=False, nargs="?", const=True,
        help="Toggles whether or not to use a clipped loss for the value function, as per the paper.")
    parser.add_argument("--ent-coef", type=float, default=0.0,
        help="coefficient of the entropy")
    parser.add_argument("--vf-coef", type=float, default=0.5,
        help="coefficient of the value function")
    parser.add_argument("--max-grad-norm", type=float, default=0.5,
        help="the maximum norm for the gradient clipping")
    parser.add_argument("--target-kl", type=float, default=None,
        help="the target KL divergence threshold")
    parser.add_argument("--tau", type=float, default=0.5,
        help="the parameter for trade off subtasks")
    
    # Env args 
    args = parser.parse_args()
    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    # fmt: on
    return args


# def make_env(env_id, idx, capture_video, run_name, gamma, args, env_cfg=None):
def make_env(env_id, idx, env_mode='single', num_goals=1):
    def thunk():
        if env_mode == "single":
            env = envs_gymnasium.MultiRewardsHomoNav(
                init_x_normal=(1, 0),
                init_y_normal=(1, 0),
                v_max=0.5,
                single_goal=True,
                double_goal_reverse=False,
                eval=False,
            )
        elif env_mode == "double":
            env = envs_gymnasium.MultiRewardsHomoNav(
                init_x_normal=(1, 0),
                init_y_normal=(1, 0),
                v_max=0.5,
                single_goal=False,
                double_goal_reverse=False,
                eval=False,
            )
        elif env_mode == "double_reverse":
            env = envs_gymnasium.MultiRewardsHomoNav(
                init_x_normal=(1, 0),
                init_y_normal=(1, 0),
                v_max=0.5,
                single_goal=False,
                double_goal_reverse=True,
                eval=False,
            )
        elif env_mode == "multi":
            env = envs_gymnasium.MoreRewardsHomoNav(
                init_x_normal=(1, 0),
                init_y_normal=(1, 0),
                v_max=0.5,
                single_goal=False,
                double_goal_reverse=True,
                eval=False,
                n_goals=num_goals,
            )
        num_rewards = env.num_rewards
        env = gym.wrappers.FlattenObservation(env)
        env = RecordEpisodeVectorizedStatistics(env, num_rewards=num_rewards)
        env = gym.wrappers.ClipAction(env)

        return env

    return thunk


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    def __init__(self, envs, n_rewards=2):
        super().__init__()
        self.n_rewards = n_rewards
        hid = 64
        self.obs_shape = np.array(envs.single_observation_space.shape)
        self.action_shape = np.array(envs.single_action_space.shape)
        self.critic = nn.Sequential(
            layer_init(nn.Linear(int(self.obs_shape.prod()), hid)),
            nn.Tanh(),
            layer_init(nn.Linear(hid, hid)),
            nn.Tanh(),
            layer_init(nn.Linear(hid, n_rewards), std=1.0),
        )
        
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(int(self.obs_shape.prod()), hid)),
            nn.Tanh(),
            layer_init(nn.Linear(hid, hid)),
            nn.Tanh(),
            layer_init(nn.Linear(hid, int(self.action_shape.prod())), std=0.01),
            nn.Tanh() 
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, np.prod(envs.single_action_space.shape)))

    def get_value(self, x):
        """vectorized value function
        """
        value = self.critic(x)
        return value  # [num_envs, num_rewards]

    def get_action_and_value(self, x, action=None):
        action_mean = self.actor_mean(x)
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        probs = Normal(action_mean, action_std)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), self.get_value(x)


if __name__ == "__main__":
    args = parse_args()

    exp_num = 0 
    run_name = f"{args.exp_name}_{args.env_id}-"
    while True:
        if os.path.exists(f"./runs_lexi/{run_name}{str(exp_num)}"):
            exp_num += 1
        else:
            run_name = run_name + str(exp_num)
            model_path = f'./models_lexi/{run_name}'
            break 

    if args.save_model or args.save_best_model:
        model_path = f'./models_lexi/{run_name}'
        os.makedirs(model_path, exist_ok=True)

    if args.plot_logger:
        from rl_plotter.logger import Logger

        logger = Logger(
            log_dir="./runs_lexi/",
            exp_name=args.exp_name,
            env_name=f"{args.env_id}",
            seed=args.seed,
        )

    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )
    writer = SummaryWriter(f"runs_lexi/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # env setup
    env_mode = args.env_mode
    envs = SyncVectorRewardsEnv(
        [make_env(args.env_id, i, env_mode, args.num_goals) for i in range(args.num_envs)],
    )
    num_rewards = envs.envs[0].unwrapped.num_rewards
    best_rewards = [-np.inf] * num_rewards

    assert isinstance(envs.single_action_space, gym.spaces.Box), "only continuous action space is supported"

    agent = Agent(envs, n_rewards=num_rewards).to(device)
    
    actor_optimizer = optim.Adam([{'params': list(agent.actor_mean.parameters())+[agent.actor_logstd]}], lr=args.learning_rate, eps=1e-5)
    critic_optimizer = optim.Adam(agent.critic.parameters(), lr=args.learning_rate, eps=1e-5)

    # ALGO Logic: Storage setup
    obs = torch.zeros((args.num_steps, args.num_envs) + (envs.single_observation_space.shape[0],)).to(device)
    actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs, num_rewards)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs, num_rewards)).to(device)

    # TRY NOT TO MODIFY: start the game
    global_step = 0
    start_time = time.time()
    next_obs, _ = envs.reset(seed=args.seed)
    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(args.num_envs).to(device)
    num_updates = args.total_timesteps // args.batch_size

    for update in range(1, num_updates + 1):

        # Annealing the rate if instructed to do so.
        if args.anneal_lr:
            frac = 1.0 - (update - 1.0) / num_updates
            lrnow = frac * args.learning_rate
            actor_optimizer.param_groups[0]["lr"] = lrnow
            critic_optimizer.param_groups[0]["lr"] = lrnow

        for step in range(0, args.num_steps):
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done

            # ALGO LOGIC: action logic
            with torch.no_grad(): 
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value
            actions[step] = action
            logprobs[step] = logprob

            # TRY NOT TO MODIFY: execute the game and log data.
            next_obs, reward, terminated, truncated, infos = envs.step(action.cpu().numpy())
            done = np.logical_or(terminated, truncated)
            rewards[step] = torch.tensor(reward, dtype=torch.float32).to(device).view(-1, num_rewards)
            next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(done).to(device)

            # Only print when at least 1 env is done
            if "final_info" not in infos:
                continue

            for info in infos["final_info"]:
                # Skip the envs that are not done
                if info is None:
                    continue
                print(f"global_step={global_step}, episodic_return={info['episode']['r']}")
                for i, value in enumerate(info["episode"]["r"][0]):
                    writer.add_scalar(f"charts/episodic_return_{i}", value, global_step)
                writer.add_scalar("charts/episodic_length", info["episode"]["l"], global_step)
                
                if args.plot_logger:
                    logger.update(
                        score=[info["episode"]["r"]], 
                        total_steps=global_step,
                        )

                # SIMPLE SAVE RULES 
                if args.save_best_model:
                    if num_rewards == 1: 
                        if info['episode']['r'][0][0] >= best_rewards[0]:
                            jit_model = torch.jit.script(agent.cpu())
                            torch.jit.save(jit_model, os.path.join(model_path, 'best_agent.pt'))                        
                            best_rewards[0] = info['episode']['r'][0][0]

                    elif num_rewards == 2:
                        if info['episode']['r'][0][0] >= best_rewards[0]:
                            jit_model = torch.jit.script(agent.cpu())
                            torch.jit.save(jit_model, os.path.join(model_path, 'best_agent.pt'))                        
                            best_rewards[0] = info['episode']['r'][0][0]
                            best_rewards[1] = info['episode']['r'][0][1]
                        
                        if info['episode']['r'][0][0] >= best_rewards[0] * 0.99 and info['episode']['r'][0][1] >= best_rewards[1]:
                            jit_model = torch.jit.script(agent.cpu())
                            torch.jit.save(jit_model, os.path.join(model_path, 'best_agent.pt'))                        
                            best_rewards[0] = info['episode']['r'][0][0]
                            best_rewards[1] = info['episode']['r'][0][1]
                    
                    elif num_rewards == 3: 
                        if info['episode']['r'][0][0] > best_rewards[0]:
                            jit_model = torch.jit.script(agent.cpu())
                            torch.jit.save(jit_model, os.path.join(model_path, 'best_agent.pt'))
                            for p in range(num_rewards):
                                best_rewards[p] = info['episode']['r'][0][p]
                        if info['episode']['r'][0][0] >= best_rewards[0] and info['episode']['r'][0][1] > best_rewards[1]:
                            jit_model = torch.jit.script(agent.cpu())
                            torch.jit.save(jit_model, os.path.join(model_path, 'best_agent.pt'))
                            for p in range(num_rewards):
                                best_rewards[p] = info['episode']['r'][0][p]
                        if info['episode']['r'][0][0] >= best_rewards[0] and info['episode']['r'][0][1] >= best_rewards[1] and info['episode']['r'][0][2] > best_rewards[2]:
                            jit_model = torch.jit.script(agent.cpu())
                            torch.jit.save(jit_model, os.path.join(model_path, 'best_agent.pt'))
                            save = True 
                            for p in range(num_rewards):
                                if info['episode']['r'][0][p] < best_rewards[p]:
                                    save = False
                                    break
                            if save:
                                for p in range(num_rewards):
                                    best_rewards[p] = info['episode']['r'][0][p]

                    elif num_rewards == 4: 
                        if info['episode']['r'][0][0] > best_rewards[0]:
                            jit_model = torch.jit.script(agent.cpu())
                            torch.jit.save(jit_model, os.path.join(model_path, 'best_agent.pt'))
                            for p in range(num_rewards):
                                best_rewards[p] = info['episode']['r'][0][p]
                        
                        if info['episode']['r'][0][0] >= best_rewards[0] and info['episode']['r'][0][1] > best_rewards[1]:
                            jit_model = torch.jit.script(agent.cpu())
                            torch.jit.save(jit_model, os.path.join(model_path, 'best_agent.pt'))
                            for p in range(num_rewards):
                                best_rewards[p] = info['episode']['r'][0][p]
                        
                        if info['episode']['r'][0][0] >= best_rewards[0] and info['episode']['r'][0][1] >= best_rewards[1] and info['episode']['r'][0][2] > best_rewards[2]:
                            jit_model = torch.jit.script(agent.cpu())
                            torch.jit.save(jit_model, os.path.join(model_path, 'best_agent.pt'))
                            for p in range(num_rewards):
                                best_rewards[p] = info['episode']['r'][0][p]
                        
                        if info['episode']['r'][0][0] >= best_rewards[0] and info['episode']['r'][0][1] >= best_rewards[1] and info['episode']['r'][0][2] >= best_rewards[2] and info['episode']['r'][0][3] > best_rewards[3]:
                            jit_model = torch.jit.script(agent.cpu())
                            torch.jit.save(jit_model, os.path.join(model_path, 'best_agent.pt'))
                            for p in range(num_rewards):
                                best_rewards[p] = info['episode']['r'][0][p]

        # bootstrap value if not done
        with torch.no_grad():
            next_value = agent.get_value(next_obs).view(-1, num_rewards)
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = torch.zeros(num_rewards).to(device)
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal.unsqueeze(-1) - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal.unsqueeze(-1) * lastgaelam
            returns = advantages + values

        # flatten the batch
        b_obs = obs.reshape((-1,) + (envs.single_observation_space.shape[0],))
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1, num_rewards)
        b_returns = returns.reshape(-1, num_rewards)
        b_values = values.reshape(-1, num_rewards)
                
        # Optimizing the policy and value network
        b_inds = np.arange(args.batch_size)
        clipfracs = []
        for epoch in range(args.update_epochs):
            proj_dots = [] 
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], b_actions[mb_inds])
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean(dim=0)) / (mb_advantages.std(dim=0) + 1e-8)

                """Gradient Projection: project graident to the nearest feasible region with high priority constraints 
                    min ||d - \nabla_\theta L_N||^2 
                    s.t. \nabla_\theta L_j^T d >= 0  j = 1, ..., N-1
                """
                pg_losses_1 = -mb_advantages * ratio.unsqueeze(-1)  # [mb_size, num_rewards]
                pg_losses_2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef).unsqueeze(-1)
                pg_losses_mean = torch.max(pg_losses_1, pg_losses_2).mean(dim=0)  # [num_rewards]

                pg_grads = [] 
                for i in range(mb_advantages.shape[1]):
                    actor_optimizer.zero_grad()
                    pg_losses_mean[i].backward(retain_graph=True)
                    g_i_0 = torch.cat([param.grad.view(-1) for param in agent.actor_mean.parameters()])
                    g_i_1 = agent.actor_logstd.grad.view(-1)
                    g_i = torch.cat([g_i_0, g_i_1])
                    pg_grads.append(g_i.detach())

                pg_grads = [g / (g.norm(p=2) + 1e-8) for g in pg_grads]
                
                g_highest = pg_grads[0]

                m = len(pg_grads)
                obj_idx = np.random.randint(0, m)

                pg_grads = pg_grads[:obj_idx+1]
                m_new = len(pg_grads)

                if args.optimize_method == 'dykstra':
                    old_d = pg_grads[-1].clone()
                    for i in reversed(range(1, m_new+1)):
                        d = sop_dykstra(-1, pg_grads[:i], device)
                        old_d = d.clone()
                        if d @ d > 1e-6:  # feasible
                            break

                    d = old_d
                        
                elif args.optimize_method in ['CLARABEL', 'SCS', 'OSQP']:
                    """Using CVX"""
                    old_d = pg_grads[-1].clone()
                    for i in reversed(range(1, m_new+1)):
                        d = cp.Variable(pg_grads[-1].shape[0])
                        pg_target = pg_grads[-1].cpu().numpy()
                        if args.optimize_method == 'OSQP':
                            obj = cp.Minimize(cp.sum_squares(d - pg_target))
                        else:
                            obj = cp.Minimize(cp.norm(d - pg_target, p=2))
                        cons = [pg_grads[j].cpu().numpy().T @ d >= 0 for j in range(i-1)]
                        problem = cp.Problem(obj, cons)
                        
                        if args.optimize_method == 'OSQP':
                            problem.solve(solver=args.optimize_method, eps_abs=1e-4, eps_rel=1e-4, max_iter=2000)
                        elif args.optimize_method == 'CLARABEL':
                            problem.solve(solver=cp.CLARABEL, tol_gap_abs=1e-4, tol_gap_rel=1e-4, tol_feas=1e-4, verbose=False)
                        elif args.optimize_method == 'SCS':
                            problem.solve(solver=args.optimize_method, eps=1e-4, max_iters=2000)
                        
                        # Check if solution is valid
                        if d.value is not None and not np.isnan(d.value).any():
                            d = torch.FloatTensor(d.value).to(device)
                            old_d = d.clone()
                            if d @ d > 1e-6:
                                break
                    d = old_d 
                
                # # apply gradient back 
                p_idx = 0 
                for p in agent.actor_mean.parameters():
                    n = p.numel() 
                    p.grad = d[p_idx:p_idx + n].view_as(p)
                    p_idx += n
                agent.actor_logstd.grad = d[-int(agent.action_shape.prod()):].view_as(agent.actor_logstd)
                
                nn.utils.clip_grad_norm_(agent.actor_mean.parameters(), args.max_grad_norm)
                nn.utils.clip_grad_norm_([agent.actor_logstd], args.max_grad_norm)
                actor_optimizer.step()

                # Value loss
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                critic_loss = v_loss * args.vf_coef

                critic_optimizer.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(agent.critic.parameters(), args.max_grad_norm)
                critic_optimizer.step()

            if args.target_kl is not None:
                if approx_kl > args.target_kl:
                    break
                
        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
        
        writer.add_scalar("charts/learning_rate", actor_optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_losses_mean[0].item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)
        writer.add_scalar("losses/explained_variance", explained_var, global_step)
        print("SPS:", int(global_step / (time.time() - start_time)))
        writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

        if args.save_model and (update + 1) % args.save_interval == 0:
            jit_model = torch.jit.script(agent.cpu())
            torch.jit.save(jit_model, os.path.join('models_lexi', run_name, f'agent_{update+1}.pt'))

    envs.close()
    writer.close()
