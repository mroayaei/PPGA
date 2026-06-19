import torch
import robotic_warehouse
import lbforaging
import gym

from a2c import A2C
from utils import create_agents, collect_agent_actions
from wrappers import RecordEpisodeStatistics, TimeLimit

path = "pretrained/rware-small-4ag"
env_name = "rware-small-4ag-v1"
time_limit = 500 # 25 for LBF

RUN_STEPS = 1500

env = gym.make(env_name)
env = TimeLimit(env, time_limit)
env = RecordEpisodeStatistics(env)

agents = create_agents(
    A2C, env.observation_space, env.action_space,
    lr=0.1, adam_eps=0.1, recurrent_policy=False,
    num_steps=1, num_processes=1, device="cpu",
)

for agent in agents:
    agent.restore(path + f"/agent{agent.agent_id}")

obs = env.reset()

for i in range(RUN_STEPS):
    obs = [torch.from_numpy(o) for o in obs]
    obs_per_agent = [obs[agent.agent_id] for agent in agents]
    _, actions, _, _ = collect_agent_actions(
        agents, obs_per_agent, [None] * len(agents), [None] * len(agents),
    )
    actions = [a.item() for a in actions]
    env.render()
    obs, _, done, info = env.step(actions)
    if all(done):
        obs = env.reset()
        print("--- Episode Finished ---")
        print(f"Episode rewards: {sum(info['episode_reward'])}")
        print(info)
        print(" --- ")


