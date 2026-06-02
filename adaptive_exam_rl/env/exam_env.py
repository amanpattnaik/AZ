"""
OpenAI Gym-compatible environment for adaptive question sequencing.
The RL agent selects the next question; the environment simulates a student response.
"""
import numpy as np
from typing import Tuple, Dict, Optional, List
from data.question_bank import Question, build_question_bank
from env.student_state import StudentState, ResponseRecord
from env.reward import RetentionReward


class AdaptiveExamEnv:
    """
    State:  continuous vector encoding student knowledge (StudentState.to_vector)
    Action: integer index into question bank (0 … n_questions-1)
    Reward: retention-focused composite (RetentionReward)

    Episode ends after max_steps questions or when all questions have been seen twice.
    """

    def __init__(self, max_steps: int = 20, seed: Optional[int] = None):
        self.questions: List[Question] = build_question_bank()
        self.n_actions = len(self.questions)
        self.max_steps = max_steps
        self.reward_fn = RetentionReward()
        self.rng = np.random.default_rng(seed)

        # Simulated student profile (used during training to generate responses)
        self._sim_mastery: Dict[str, float] = {}

        self.student: Optional[StudentState] = None
        self._steps_since_kc: Dict[str, int] = {}

    # ── Gym interface ────────────────────────────────────────────────────────

    @property
    def observation_dim(self) -> int:
        return StudentState.STATE_DIM

    def reset(self, sim_mastery: Optional[Dict[str, float]] = None) -> np.ndarray:
        """
        Reset for a new student/episode.
        sim_mastery: override simulated student knowledge (for training diversity).
        """
        self.student = StudentState(max_steps=self.max_steps)
        self._steps_since_kc = {}

        if sim_mastery is not None:
            self._sim_mastery = sim_mastery
        else:
            # Random student profile for training
            self._sim_mastery = {
                kc: float(self.rng.beta(2, 3))   # skewed toward less-mastered
                for kc in StudentState.ALL_KCS
            }

        return self.student.to_vector()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        action: question index
        Returns: (next_state, reward, done, info)
        """
        assert self.student is not None, "Call reset() first"
        q = self.questions[action]

        # Simulate student answering
        correct, time_taken, confidence = self._simulate_response(q)

        record = ResponseRecord(
            question_id=q.id,
            topic=q.topic,
            knowledge_components=q.knowledge_components,
            correct=correct,
            time_taken=time_taken,
            confidence=confidence,
            difficulty=q.difficulty,
            bloom_level=q.bloom_level,
            timestamp=self.student.step,
        )

        # Compute reward BEFORE updating state
        reward = self.reward_fn.compute(self.student, record, self._steps_since_kc.copy())

        # Update state
        self.student.record_response(record)
        for kc in q.knowledge_components:
            self._steps_since_kc[kc] = 0
        for kc in self._steps_since_kc:
            if kc not in q.knowledge_components:
                self._steps_since_kc[kc] += 1

        done = self.student.step >= self.max_steps
        next_state = self.student.to_vector()

        info = {
            "question_id": q.id,
            "topic": q.topic,
            "difficulty": q.difficulty,
            "correct": correct,
            "confidence": confidence,
            "time_taken": time_taken,
            "kc_mastery": self.student.get_kc_mastery_dict(),
            "overall_mastery": self.student.overall_mastery(),
            "bloom_level": q.bloom_level,
        }
        return next_state, reward, done, info

    # ── Student simulator ────────────────────────────────────────────────────

    def _simulate_response(self, q: Question) -> Tuple[bool, float, float]:
        """
        Simulate student answering question q given _sim_mastery.
        Models:
          - P(correct) = weighted avg mastery over KCs, adjusted by difficulty
          - Time drawn from lognormal (harder Qs take longer)
          - Confidence correlates with mastery but has noise
        """
        kc_mastery = np.mean([
            self._sim_mastery.get(kc, 0.3) for kc in q.knowledge_components
        ])

        # Probability of correct answer (skill - difficulty sigmoid)
        logit = 3.0 * (kc_mastery - q.difficulty)
        p_correct = 1 / (1 + np.exp(-logit))
        correct = bool(self.rng.random() < p_correct)

        # Time: harder questions + lower mastery → slower
        mean_time = 20 + 80 * q.difficulty * (1.5 - kc_mastery)
        time_taken = float(np.clip(self.rng.lognormal(np.log(mean_time), 0.4), 5, 180))

        # Confidence: correlated with mastery, noisy, biased slightly high
        raw_conf = kc_mastery + self.rng.normal(0.05, 0.15)
        confidence = float(np.clip(raw_conf, 0.0, 1.0))

        return correct, time_taken, confidence

    # ── Action masking (prevent repeating same Q too soon) ───────────────────

    def valid_actions(self, repeat_penalty_window: int = 3) -> np.ndarray:
        """
        Returns boolean mask of valid actions.
        Avoids re-asking the exact same question within recent window.
        """
        mask = np.ones(self.n_actions, dtype=bool)
        if self.student:
            recent_ids = {r.question_id for r in list(self.student.recent_window)}
            for i, q in enumerate(self.questions):
                if q.id in recent_ids:
                    mask[i] = False
        return mask

    def render(self, action: Optional[int] = None):
        if self.student is None:
            print("Environment not initialized.")
            return
        print(f"\n{'='*60}")
        print(f"Step {self.student.step}/{self.max_steps}")
        print(f"Overall mastery: {self.student.overall_mastery():.1%}")
        print(f"Weakest topic:   {self.student.weakest_topic()}")
        print(f"Strongest topic: {self.student.strongest_topic()}")
        if action is not None:
            q = self.questions[action]
            print(f"Next question:   [{q.topic}] D={q.difficulty:.2f} Bloom={q.bloom_level}")
            print(f"  {q.text}")
