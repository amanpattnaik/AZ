"""
Training loop for the Adaptive Exam Question Sequencer.

Key ideas:
  - Each episode = one student session (N questions)
  - Diverse simulated student profiles to generalize across ability levels
  - Metrics tracked: episode reward, mastery gain, topic coverage
"""
import argparse
import os
import numpy as np
from collections import deque
from env.exam_env import AdaptiveExamEnv
from env.student_state import StudentState
from agent.dqn_agent import DQNAgent


def sample_student_profile(rng: np.random.Generator, profile_type: str = "random") -> dict:
    """Generate diverse student profiles to train on."""
    if profile_type == "beginner":
        mastery_range = (0.05, 0.3)
    elif profile_type == "intermediate":
        mastery_range = (0.3, 0.6)
    elif profile_type == "advanced":
        mastery_range = (0.6, 0.9)
    else:
        # Fully random — most realistic
        mastery_range = (0.05, 0.95)

    return {kc: float(rng.uniform(*mastery_range)) for kc in StudentState.ALL_KCS}


def train(
    n_episodes: int = 3000,
    max_steps: int = 20,
    save_dir: str = "checkpoints",
    eval_every: int = 100,
    seed: int = 42,
):
    os.makedirs(save_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    env   = AdaptiveExamEnv(max_steps=max_steps, seed=seed)
    agent = DQNAgent(
        state_dim=env.observation_dim,
        n_actions=env.n_actions,
        lr=3e-4,
        gamma=0.95,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=8000,
        buffer_size=15_000,
        batch_size=64,
        target_update_freq=300,
    )

    reward_window   = deque(maxlen=100)
    mastery_window  = deque(maxlen=100)
    coverage_window = deque(maxlen=100)
    best_avg_reward = -float("inf")

    print(f"Training for {n_episodes} episodes | state_dim={env.observation_dim} | n_actions={env.n_actions}")
    print(f"Device: {agent.device}\n")

    for episode in range(1, n_episodes + 1):
        # Rotate through student profiles for curriculum diversity
        profile_type = rng.choice(["random", "beginner", "intermediate", "advanced"],
                                   p=[0.5, 0.2, 0.2, 0.1])
        student_profile = sample_student_profile(rng, profile_type)

        state = env.reset(sim_mastery=student_profile)
        initial_mastery = env.student.overall_mastery()

        ep_reward = 0.0
        topics_seen = set()

        for _ in range(max_steps):
            valid_mask = env.valid_actions()
            action = agent.select_action(state, valid_mask)
            next_state, reward, done, info = env.step(action)

            agent.store(state, action, reward, next_state, done, valid_mask.astype(np.float32))
            agent.learn()

            ep_reward += reward
            topics_seen.add(info["topic"])
            state = next_state

            if done:
                break

        final_mastery  = env.student.overall_mastery()
        mastery_gain   = final_mastery - initial_mastery
        topic_coverage = len(topics_seen) / len(StudentState.TOPICS)

        reward_window.append(ep_reward)
        mastery_window.append(mastery_gain)
        coverage_window.append(topic_coverage)

        if episode % 50 == 0:
            avg_r  = np.mean(reward_window)
            avg_mg = np.mean(mastery_window)
            avg_tc = np.mean(coverage_window)
            print(
                f"Ep {episode:5d} | ε={agent.epsilon:.3f} | "
                f"AvgRew={avg_r:+.3f} | MasteryGain={avg_mg:+.3f} | "
                f"TopicCov={avg_tc:.1%} | Loss={agent.loss_history[-1] if agent.loss_history else 0:.4f}"
            )

        if episode % eval_every == 0:
            eval_reward = evaluate(agent, env, n_eval=20, max_steps=max_steps, seed=seed + episode)
            print(f"  → EVAL avg reward: {eval_reward:+.3f}")

            if eval_reward > best_avg_reward:
                best_avg_reward = eval_reward
                agent.save(os.path.join(save_dir, "best_agent.pt"))

    agent.save(os.path.join(save_dir, "final_agent.pt"))
    print("\nTraining complete.")
    return agent


def evaluate(
    agent: DQNAgent,
    env: AdaptiveExamEnv,
    n_eval: int = 50,
    max_steps: int = 20,
    seed: int = 0,
) -> float:
    rng = np.random.default_rng(seed)
    total_rewards = []
    mastery_gains = []

    for _ in range(n_eval):
        profile = {kc: float(rng.uniform(0.05, 0.9)) for kc in StudentState.ALL_KCS}
        state = env.reset(sim_mastery=profile)
        initial = env.student.overall_mastery()
        ep_reward = 0.0

        for _ in range(max_steps):
            valid_mask = env.valid_actions()
            action = agent.greedy_action(state, valid_mask)
            state, reward, done, _ = env.step(action)
            ep_reward += reward
            if done:
                break

        total_rewards.append(ep_reward)
        mastery_gains.append(env.student.overall_mastery() - initial)

    avg_r = float(np.mean(total_rewards))
    avg_mg = float(np.mean(mastery_gains))
    print(f"  [eval] AvgReward={avg_r:+.3f} | AvgMasteryGain={avg_mg:+.3f}")
    return avg_r


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Adaptive Exam RL Agent")
    parser.add_argument("--episodes",  type=int, default=3000)
    parser.add_argument("--steps",     type=int, default=20)
    parser.add_argument("--save-dir",  type=str, default="checkpoints")
    parser.add_argument("--eval-every",type=int, default=100)
    parser.add_argument("--seed",      type=int, default=42)
    args = parser.parse_args()

    train(
        n_episodes=args.episodes,
        max_steps=args.steps,
        save_dir=args.save_dir,
        eval_every=args.eval_every,
        seed=args.seed,
    )
