import myosuite  # noqa
import torch
from myosuite.utils import gym

import deprl

SEED = 1


def helper_env_loop(env):
    policy = deprl.load_baseline(env)
    policy.noisy = False
    base_env = env.unwrapped
    returns = []
    qpos = []
    for _ in range(5):
        ret = 0
        base_env.seed(SEED)
        obs, _ = env.reset()
        for _ in range(500):
            action = policy(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            deprl.mujoco_render(base_env)
            ret += reward
            qpos.append(base_env.sim.data.qpos[1])
            if terminated or truncated:
                break
        returns.append(ret)
    env.close()
    return returns, qpos


def render_myolegwalk():
    name = "myoLegWalk-v0"
    env = gym.make(name, reset_type="random")
    torch.manual_seed(SEED)
    helper_env_loop(env)


def render_chasetag():
    name = "myoChallengeChaseTagP1-v0"
    env = gym.make(name, reset_type="init")
    helper_env_loop(env)


def render_relocate():
    name = "myoChallengeRelocateP1-v0"
    env = gym.make(name)
    torch.manual_seed(SEED)
    helper_env_loop(env)


if __name__ == "__main__":
    render_chasetag()
    render_myolegwalk()
    render_relocate()
