"""
Double DQN agent with:
  - Prioritized experience replay
  - Action masking (no repeating recent questions)
  - Dueling network architecture (value + advantage streams)
  - Epsilon-greedy exploration with decay
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from typing import Optional, Tuple
import random


# ── Network ──────────────────────────────────────────────────────────────────

class DuelingDQN(nn.Module):
    """
    Dueling architecture: separates state value V(s) from per-action advantage A(s,a).
    Q(s,a) = V(s) + A(s,a) - mean(A(s,·))
    Better for problems where many actions have similar value (common in question selection).
    """
    def __init__(self, state_dim: int, n_actions: int, hidden: int = 256):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
        )
        self.value_stream = nn.Sequential(
            nn.Linear(hidden // 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden // 2, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shared = self.shared(x)
        value  = self.value_stream(shared)
        adv    = self.advantage_stream(shared)
        return value + adv - adv.mean(dim=-1, keepdim=True)


# ── Prioritized Replay Buffer ─────────────────────────────────────────────────

class PrioritizedReplayBuffer:
    """
    Prioritized experience replay: samples transitions proportional to |TD error|.
    Ensures important transitions (high error = surprising outcomes) are learned from more.
    """
    def __init__(self, capacity: int = 10_000, alpha: float = 0.6, beta_start: float = 0.4):
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta_start
        self.beta_increment = (1.0 - beta_start) / 100_000

        self.buffer: deque = deque(maxlen=capacity)
        self.priorities: deque = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done, valid_mask):
        max_priority = max(self.priorities, default=1.0)
        self.buffer.append((state, action, reward, next_state, done, valid_mask))
        self.priorities.append(max_priority)

    def sample(self, batch_size: int) -> Tuple:
        self.beta = min(1.0, self.beta + self.beta_increment)

        priorities = np.array(self.priorities, dtype=np.float32)
        probs = priorities ** self.alpha
        probs /= probs.sum()

        indices = np.random.choice(len(self.buffer), batch_size, p=probs, replace=False)

        # Importance sampling weights to correct bias
        total = len(self.buffer)
        weights = (total * probs[indices]) ** (-self.beta)
        weights /= weights.max()

        batch = [self.buffer[i] for i in indices]
        states, actions, rewards, next_states, dones, valid_masks = zip(*batch)

        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.float32),
            np.array(valid_masks, dtype=np.float32),
            indices,
            weights.astype(np.float32),
        )

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray):
        for idx, err in zip(indices, td_errors):
            self.priorities[idx] = abs(err) + 1e-6

    def __len__(self):
        return len(self.buffer)


# ── DQN Agent ────────────────────────────────────────────────────────────────

class DQNAgent:

    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        lr: float = 3e-4,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: int = 5000,
        buffer_size: int = 10_000,
        batch_size: int = 64,
        target_update_freq: int = 200,
        device: Optional[str] = None,
    ):
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.steps_done = 0

        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.online_net = DuelingDQN(state_dim, n_actions).to(self.device)
        self.target_net = DuelingDQN(state_dim, n_actions).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)
        self.replay = PrioritizedReplayBuffer(capacity=buffer_size)
        self.loss_history = []

    # ── Action selection ──────────────────────────────────────────────────────

    def select_action(self, state: np.ndarray, valid_mask: Optional[np.ndarray] = None) -> int:
        """
        Epsilon-greedy with action masking.
        Invalid actions (recently seen) are masked out before argmax.
        """
        self.epsilon = self.epsilon_end + (1.0 - self.epsilon_end) * np.exp(
            -self.steps_done / self.epsilon_decay
        )
        self.steps_done += 1

        if valid_mask is None:
            valid_mask = np.ones(self.n_actions, dtype=bool)

        valid_indices = np.where(valid_mask)[0]

        if random.random() < self.epsilon:
            return int(random.choice(valid_indices))

        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.online_net(state_t).squeeze(0).cpu().numpy()

        # Mask invalid actions with very negative value
        masked_q = q_values.copy()
        masked_q[~valid_mask] = -1e9
        return int(np.argmax(masked_q))

    def greedy_action(self, state: np.ndarray, valid_mask: Optional[np.ndarray] = None) -> int:
        """Pure greedy (no exploration). Use at eval time."""
        if valid_mask is None:
            valid_mask = np.ones(self.n_actions, dtype=bool)
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.online_net(state_t).squeeze(0).cpu().numpy()
        masked_q = q_values.copy()
        masked_q[~valid_mask] = -1e9
        return int(np.argmax(masked_q))

    # ── Learning ──────────────────────────────────────────────────────────────

    def store(self, state, action, reward, next_state, done, valid_mask):
        self.replay.push(state, action, reward, next_state, done, valid_mask)

    def learn(self) -> Optional[float]:
        if len(self.replay) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones, valid_masks, indices, weights = \
            self.replay.sample(self.batch_size)

        states_t      = torch.FloatTensor(states).to(self.device)
        actions_t     = torch.LongTensor(actions).to(self.device)
        rewards_t     = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t       = torch.FloatTensor(dones).to(self.device)
        weights_t     = torch.FloatTensor(weights).to(self.device)
        valid_masks_t = torch.BoolTensor(valid_masks.astype(bool)).to(self.device)

        # Double DQN: online net selects action, target net evaluates
        current_q = self.online_net(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_online = self.online_net(next_states_t)
            # Mask invalid next actions
            next_q_online = next_q_online.masked_fill(~valid_masks_t, -1e9)
            next_actions  = next_q_online.argmax(dim=1)
            next_q_target = self.target_net(next_states_t).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target_q = rewards_t + self.gamma * next_q_target * (1 - dones_t)

        td_errors = (target_q - current_q).detach().cpu().numpy()
        self.replay.update_priorities(indices, td_errors)

        loss = (weights_t * nn.functional.huber_loss(current_q, target_q, reduction="none")).mean()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), 1.0)
        self.optimizer.step()

        if self.steps_done % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        loss_val = loss.item()
        self.loss_history.append(loss_val)
        return loss_val

    def save(self, path: str):
        torch.save({
            "online": self.online_net.state_dict(),
            "target": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "steps_done": self.steps_done,
            "epsilon": self.epsilon,
        }, path)
        print(f"Agent saved → {path}")

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.online_net.load_state_dict(ckpt["online"])
        self.target_net.load_state_dict(ckpt["target"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.steps_done = ckpt["steps_done"]
        self.epsilon = ckpt["epsilon"]
        print(f"Agent loaded ← {path}")
