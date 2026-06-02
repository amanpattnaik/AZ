"""
Interactive demo: run a live adaptive exam session.
A trained agent (or untrained) selects questions; you answer them.

Usage:
  python demo.py                      # uses random agent
  python demo.py --model checkpoints/best_agent.pt
  python demo.py --simulate           # fully automated simulation
"""
import argparse
import os
import sys
import time
import numpy as np
from env.exam_env import AdaptiveExamEnv
from env.student_state import StudentState
from agent.dqn_agent import DQNAgent


CONFIDENCE_LABELS = {1: "Very Low", 2: "Low", 3: "Medium", 4: "High", 5: "Very High"}
BAR = "█"


def progress_bar(value: float, width: int = 20) -> str:
    filled = round(value * width)
    return BAR * filled + "░" * (width - filled)


def print_mastery_dashboard(student: StudentState):
    print("\n" + "─" * 60)
    print("  KNOWLEDGE DASHBOARD")
    print("─" * 60)
    for topic in StudentState.TOPICS:
        m = student.topic_mastery(topic)
        bar = progress_bar(m, 20)
        print(f"  {topic:<22} {bar} {m:.0%}")
    print(f"\n  Overall Mastery: {student.overall_mastery():.1%}")
    print("─" * 60 + "\n")


def run_interactive(agent: DQNAgent, env: AdaptiveExamEnv, n_questions: int = 15):
    print("\n" + "=" * 60)
    print("  ADAPTIVE EXAM — Personalized by RL Agent")
    print("  Goal: maximize YOUR learning retention")
    print("=" * 60)

    state = env.reset()
    total_reward = 0.0
    session_log = []

    for q_num in range(1, n_questions + 1):
        valid_mask = env.valid_actions()
        action = agent.greedy_action(state, valid_mask)
        q = env.questions[action]

        print(f"\n[Question {q_num}/{n_questions}]  Topic: {q.topic}  Difficulty: {q.difficulty:.2f}  Bloom: {q.bloom_level}/4")
        print(f"\n  {q.text}\n")
        for key, text in q.options.items():
            print(f"    {key}) {text}")

        # Get answer
        while True:
            ans = input("\n  Your answer (A/B/C/D): ").strip().upper()
            if ans in q.options:
                break
            print("  Please enter A, B, C, or D.")

        # Get confidence
        while True:
            try:
                conf_raw = int(input("  Confidence (1=Very Low … 5=Very High): ").strip())
                if 1 <= conf_raw <= 5:
                    confidence = (conf_raw - 1) / 4.0
                    break
            except ValueError:
                pass
            print("  Please enter 1–5.")

        correct = ans == q.correct_answer
        status = "✓ CORRECT" if correct else f"✗ WRONG  (Answer: {q.correct_answer})"
        print(f"\n  {status}")

        # Manually inject response into env (bypass simulation)
        from env.student_state import ResponseRecord
        record = ResponseRecord(
            question_id=q.id,
            topic=q.topic,
            knowledge_components=q.knowledge_components,
            correct=correct,
            time_taken=30.0,
            confidence=confidence,
            difficulty=q.difficulty,
            bloom_level=q.bloom_level,
            timestamp=env.student.step,
        )
        from env.reward import RetentionReward
        reward = RetentionReward().compute(env.student, record, env._steps_since_kc.copy())
        env.student.record_response(record)
        for kc in q.knowledge_components:
            env._steps_since_kc[kc] = 0

        state = env.student.to_vector()
        total_reward += reward
        session_log.append((q.topic, q.difficulty, correct, confidence))

    print_mastery_dashboard(env.student)
    print(f"  Session Score:        {sum(c for _, _, c, _ in session_log)}/{n_questions}")
    print(f"  Retention Reward:     {total_reward:+.3f}")
    print(f"  Weakest Topic:        {env.student.weakest_topic()}")
    print(f"  Recommended Focus:    {env.student.weakest_topic()} — keep practicing!\n")


def run_simulation(agent: DQNAgent, env: AdaptiveExamEnv, n_questions: int = 20, delay: float = 0.3):
    """Fully automated demo with a simulated student."""
    print("\n" + "=" * 60)
    print("  ADAPTIVE EXAM — Simulation Mode")
    print("=" * 60)

    # Mixed-ability student
    rng = np.random.default_rng(7)
    profile = {kc: float(rng.beta(2, 4)) for kc in StudentState.ALL_KCS}
    state = env.reset(sim_mastery=profile)

    print(f"\nSimulated student initial mastery: {env.student.overall_mastery():.1%}")
    total_reward = 0.0
    correct_count = 0

    for q_num in range(1, n_questions + 1):
        valid_mask = env.valid_actions()
        action = agent.greedy_action(state, valid_mask)
        q = env.questions[action]

        time.sleep(delay)
        print(f"\n[Q{q_num:2d}] {q.topic:<25} D={q.difficulty:.2f} Bloom={q.bloom_level} | {q.text[:55]}…")

        state, reward, done, info = env.step(action)
        total_reward += reward
        if info["correct"]:
            correct_count += 1

        kc_str = ", ".join(q.knowledge_components[:2])
        print(f"       {'✓' if info['correct'] else '✗'}  conf={info['confidence']:.2f}  "
              f"t={info['time_taken']:.0f}s  reward={reward:+.3f}  KCs: [{kc_str}]")

        if done:
            break

    print_mastery_dashboard(env.student)
    print(f"  Accuracy:         {correct_count}/{n_questions} ({correct_count/n_questions:.0%})")
    print(f"  Total Reward:     {total_reward:+.3f}")
    print(f"  Overall Mastery:  {env.student.overall_mastery():.1%}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",    type=str,  default=None)
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--questions",type=int,  default=15)
    parser.add_argument("--delay",    type=float, default=0.3)
    args = parser.parse_args()

    env   = AdaptiveExamEnv(max_steps=args.questions, seed=0)
    agent = DQNAgent(state_dim=env.observation_dim, n_actions=env.n_actions)

    if args.model and os.path.exists(args.model):
        agent.load(args.model)
    else:
        print("No trained model found — using untrained agent (random-ish selection).")

    if args.simulate:
        run_simulation(agent, env, n_questions=args.questions, delay=args.delay)
    else:
        run_interactive(agent, env, n_questions=args.questions)
