"""Compact PyTorch DQN, Double DQN, and PPO implementations."""
from __future__ import annotations

import random
from collections import deque
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


class QNet(nn.Module):
    def __init__(self, obs_size: int, action_size: int):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(obs_size, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, action_size))
    def forward(self, x): return self.layers(x)


class DQNAgent:
    def __init__(self, obs_size=11, action_size=2, double=False, lr=1e-3, gamma=.99, seed=0):
        torch.manual_seed(seed); random.seed(seed)
        self.double = double; self.gamma = gamma; self.action_size = action_size
        self.online = QNet(obs_size, action_size); self.target = QNet(obs_size, action_size)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.memory = deque(maxlen=50_000); self.rng = random.Random(seed)

    def act(self, obs, epsilon=0.0):
        if self.rng.random() < epsilon: return self.rng.randrange(self.action_size)
        with torch.no_grad(): return int(self.online(torch.as_tensor(obs, dtype=torch.float32)).argmax().item())

    def remember(self, *transition): self.memory.append(transition)

    def learn(self, batch_size=128):
        if len(self.memory) < batch_size: return None
        batch = self.rng.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        s = torch.tensor(np.asarray(states), dtype=torch.float32)
        a = torch.tensor(actions, dtype=torch.int64).unsqueeze(1)
        r = torch.tensor(rewards, dtype=torch.float32)
        ns = torch.tensor(np.asarray(next_states), dtype=torch.float32)
        d = torch.tensor(dones, dtype=torch.float32)
        q = self.online(s).gather(1, a).squeeze(1)
        with torch.no_grad():
            if self.double:
                next_a = self.online(ns).argmax(1, keepdim=True)
                next_q = self.target(ns).gather(1, next_a).squeeze(1)
            else: next_q = self.target(ns).max(1).values
            target = r + self.gamma * next_q * (1 - d)
        loss = nn.functional.smooth_l1_loss(q, target)
        self.optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.online.parameters(), 5.0); self.optimizer.step()
        return float(loss.item())

    def sync_target(self): self.target.load_state_dict(self.online.state_dict())
    def save(self, path): torch.save(self.online.state_dict(), path)
    def load(self, path): self.online.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)); self.sync_target()


class ActorCritic(nn.Module):
    def __init__(self, obs_size, action_size):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(obs_size, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh())
        self.actor = nn.Linear(128, action_size); self.critic = nn.Linear(128, 1)
    def forward(self, x):
        h = self.shared(x); return self.actor(h), self.critic(h).squeeze(-1)


class PPOAgent:
    """Clipped policy-gradient agent; collect and update one episode at a time."""
    def __init__(self, obs_size=11, action_size=2, lr=3e-4, gamma=.99, seed=0):
        torch.manual_seed(seed); self.gamma = gamma; self.model = ActorCritic(obs_size, action_size)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr); self.rng = np.random.default_rng(seed)

    def act(self, obs, deterministic=False):
        with torch.no_grad():
            logits, _ = self.model(torch.as_tensor(obs, dtype=torch.float32)); dist = Categorical(logits=logits)
            action = torch.argmax(logits) if deterministic else dist.sample()
            return int(action.item()), float(dist.log_prob(action).item()), float(self.model(torch.as_tensor(obs, dtype=torch.float32))[1].item())

    def update(self, states, actions, old_log_probs, rewards, dones, epochs=4):
        states = torch.tensor(np.asarray(states), dtype=torch.float32); actions = torch.tensor(actions, dtype=torch.int64)
        old_lp = torch.tensor(old_log_probs, dtype=torch.float32)
        returns = []; running = 0.0
        for reward, done in zip(reversed(rewards), reversed(dones)):
            running = reward + self.gamma * running * (1 - float(done)); returns.append(running)
        returns = torch.tensor(list(reversed(returns)), dtype=torch.float32)
        returns = (returns - returns.mean()) / (returns.std(unbiased=False) + 1e-8)
        for _ in range(epochs):
            logits, values = self.model(states); dist = Categorical(logits=logits)
            ratio = torch.exp(dist.log_prob(actions) - old_lp); advantage = returns - values.detach()
            policy = torch.minimum(ratio * advantage, torch.clamp(ratio, .8, 1.2) * advantage).mean()
            loss = -policy + .5 * nn.functional.mse_loss(values, returns) - .01 * dist.entropy().mean()
            self.optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.model.parameters(), .5); self.optimizer.step()

    def save(self, path): torch.save(self.model.state_dict(), path)
    def load(self, path): self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))


def train_dqn(env, episodes=100, double=False, seed=0, on_episode=None):
    agent = DQNAgent(env.observation_size, env.action_size, double=double, seed=seed)
    history = []
    total_steps = episodes * env.config.horizon
    step = 0
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep); done = False; score = 0.0; losses=[]
        while not done:
            epsilon = max(.05, 1.0 - .95 * step / max(1, total_steps * .8))
            action = agent.act(obs, epsilon); nxt, reward, done, _, _ = env.step(action)
            agent.remember(obs, action, reward, nxt, done); loss=agent.learn()
            if loss is not None: losses.append(loss)
            obs = nxt; score += reward; step += 1
            if step % 500 == 0: agent.sync_target()
        history.append(score)
        if on_episode: on_episode(ep + 1, history, float(np.mean(losses)) if losses else None)
    return agent, history


def train_ppo(env, episodes=100, seed=0, on_episode=None):
    agent = PPOAgent(env.observation_size, env.action_size, seed=seed); history = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep); done = False; score = 0.; states=[]; actions=[]; lps=[]; rewards=[]; dones=[]
        while not done:
            action, lp, _ = agent.act(obs); nxt, reward, done, _, _ = env.step(action)
            states.append(obs); actions.append(action); lps.append(lp); rewards.append(reward); dones.append(done)
            obs=nxt; score += reward
        agent.update(states, actions, lps, rewards, dones); history.append(score)
        if on_episode: on_episode(ep + 1, history, None)
    return agent, history
