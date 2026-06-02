"""
Post-session analytics: learning curves, mastery trajectories, recommendation engine.
"""
import numpy as np
import os
from typing import List, Dict
from env.student_state import StudentState, ResponseRecord


def learning_curve(history: List[ResponseRecord], window: int = 5) -> List[float]:
    """Rolling accuracy over response history."""
    if not history:
        return []
    correct = [float(r.correct) for r in history]
    curve = []
    for i in range(len(correct)):
        start = max(0, i - window + 1)
        curve.append(np.mean(correct[start:i+1]))
    return curve


def mastery_trajectory(student: StudentState, topics: List[str]) -> Dict[str, List[float]]:
    """
    Reconstruct how topic mastery evolved over the session by replaying BKT updates.
    Returns {topic: [mastery_at_each_step]}.
    """
    from env.student_state import BKTModel
    from data.question_bank import build_question_bank

    q_by_id = {q.id: q for q in build_question_bank()}
    bkt_replay = BKTModel()
    trajectories = {t: [] for t in topics}

    for record in student.history:
        for kc in record.knowledge_components:
            bkt_replay.update(kc, record.correct)
        for topic in topics:
            kcs_in_topic = [kc for kc in StudentState.ALL_KCS
                            if student._kc_in_topic(kc, topic)]
            if kcs_in_topic:
                m = np.mean([bkt_replay.get_mastery(kc) for kc in kcs_in_topic])
            else:
                m = 0.3
            trajectories[topic].append(float(m))

    return trajectories


def generate_report(student: StudentState) -> str:
    """Generate a plain-text learning report for the student."""
    lines = ["=" * 60, "  PERSONALIZED LEARNING REPORT", "=" * 60, ""]

    lines.append(f"Questions answered: {len(student.history)}")
    if student.history:
        acc = np.mean([r.correct for r in student.history])
        avg_conf = np.mean([r.confidence for r in student.history])
        lines.append(f"Accuracy:          {acc:.0%}")
        lines.append(f"Avg Confidence:    {avg_conf:.0%}")
        lines.append(f"Overall Mastery:   {student.overall_mastery():.0%}")
        lines.append("")

        lines.append("Topic Mastery:")
        for topic in StudentState.TOPICS:
            m = student.topic_mastery(topic)
            bar = "█" * round(m * 20) + "░" * (20 - round(m * 20))
            lines.append(f"  {topic:<22} {bar} {m:.0%}")
        lines.append("")

        # Recommendations
        topic_scores = {t: student.topic_mastery(t) for t in StudentState.TOPICS}
        weakest = sorted(topic_scores, key=topic_scores.get)[:2]
        strongest = sorted(topic_scores, key=topic_scores.get, reverse=True)[:2]

        lines.append("Recommendations:")
        lines.append("  Focus on (weakest):")
        for t in weakest:
            lines.append(f"    • {t} ({topic_scores[t]:.0%} mastery) — practice harder problems")
        lines.append("  Keep up (strongest):")
        for t in strongest:
            lines.append(f"    • {t} ({topic_scores[t]:.0%} mastery)")
        lines.append("")

        # Confidence calibration check
        overcont = [r for r in student.history if r.confidence > 0.7 and not r.correct]
        if len(overcont) > len(student.history) * 0.2:
            lines.append("⚠  Overconfidence detected — you rated confidence high on questions you got wrong.")
            lines.append("   Try to slow down and double-check before answering.")
        else:
            lines.append("✓  Your confidence is reasonably well-calibrated.")

    lines.append("")
    lines.append("=" * 60)
    return "\n".join(lines)


def compare_random_vs_adaptive(
    agent,
    env,
    n_trials: int = 30,
    max_steps: int = 20,
    seed: int = 99,
) -> Dict[str, float]:
    """
    Ablation: compare RL agent vs. random question ordering.
    Returns dict with mean metrics for each policy.
    """
    import random
    rng = np.random.default_rng(seed)

    rl_rewards, rl_mastery = [], []
    rand_rewards, rand_mastery = [], []

    for trial in range(n_trials):
        profile = {kc: float(rng.uniform(0.1, 0.8)) for kc in StudentState.ALL_KCS}

        # RL agent
        state = env.reset(sim_mastery=profile)
        init_m = env.student.overall_mastery()
        ep_r = 0.0
        for _ in range(max_steps):
            mask = env.valid_actions()
            action = agent.greedy_action(state, mask)
            state, r, done, _ = env.step(action)
            ep_r += r
            if done:
                break
        rl_rewards.append(ep_r)
        rl_mastery.append(env.student.overall_mastery() - init_m)

        # Random agent
        state = env.reset(sim_mastery=profile)
        init_m = env.student.overall_mastery()
        ep_r = 0.0
        for _ in range(max_steps):
            mask = env.valid_actions()
            valid = np.where(mask)[0]
            action = int(rng.choice(valid))
            state, r, done, _ = env.step(action)
            ep_r += r
            if done:
                break
        rand_rewards.append(ep_r)
        rand_mastery.append(env.student.overall_mastery() - init_m)

    return {
        "rl_avg_reward":    float(np.mean(rl_rewards)),
        "rand_avg_reward":  float(np.mean(rand_rewards)),
        "rl_mastery_gain":  float(np.mean(rl_mastery)),
        "rand_mastery_gain":float(np.mean(rand_mastery)),
        "improvement_pct":  float((np.mean(rl_rewards) - np.mean(rand_rewards)) / (abs(np.mean(rand_rewards)) + 1e-8) * 100),
    }
