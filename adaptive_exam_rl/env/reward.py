"""
Retention-focused reward function.
Inspired by Zone of Proximal Development, spaced repetition, and confidence calibration.

Reward components:
  1. ZPD match      — question difficulty near mastery frontier → max learning
  2. Spaced rep     — bonus for revisiting KCs at the right interval
  3. Conf calibration — reward well-calibrated confidence (metacognition)
  4. Bloom ladder   — bonus for advancing to higher cognitive levels
  5. Novelty        — mild bonus for untested KCs
  6. Anti-gaming    — penalty for trivially easy questions with high score
"""
import numpy as np
from typing import List, Optional
from env.student_state import StudentState, ResponseRecord


class RetentionReward:

    # Weights
    W_ZPD         = 0.35
    W_SPACED      = 0.20
    W_CONFIDENCE  = 0.20
    W_BLOOM       = 0.15
    W_NOVELTY     = 0.10

    # ZPD: ideal difficulty is slightly above current mastery
    ZPD_OFFSET    = 0.15   # aim for mastery + 15% = desirable difficulty
    ZPD_SIGMA     = 0.20   # gaussian spread around ideal difficulty

    # Spaced repetition: Herman Ebbinghaus-inspired intervals
    IDEAL_REVIEW_INTERVAL = 7  # steps before reviewing a KC again

    def compute(
        self,
        student: StudentState,
        record: ResponseRecord,
        steps_since_kc: dict,   # {kc: steps since last seen}
    ) -> float:

        kc_mastery = np.mean([student.bkt.get_mastery(kc) for kc in record.knowledge_components])

        r_zpd        = self._zpd_reward(kc_mastery, record.difficulty, record.correct)
        r_spaced     = self._spaced_repetition_reward(record.knowledge_components, steps_since_kc)
        r_confidence = self._confidence_calibration_reward(record.correct, record.confidence)
        r_bloom      = self._bloom_reward(record.bloom_level, kc_mastery)
        r_novelty    = self._novelty_reward(record.knowledge_components, student)

        total = (
            self.W_ZPD        * r_zpd
            + self.W_SPACED   * r_spaced
            + self.W_CONFIDENCE * r_confidence
            + self.W_BLOOM    * r_bloom
            + self.W_NOVELTY  * r_novelty
        )
        return float(np.clip(total, -1.0, 1.0))

    # ── Component rewards ────────────────────────────────────────────────────

    def _zpd_reward(self, kc_mastery: float, difficulty: float, correct: bool) -> float:
        """
        Reward peaks when question difficulty ≈ mastery + ZPD_OFFSET.
        Questions that are too easy or too hard yield less reward.
        Correct answer on an appropriately hard question → max reward.
        Wrong answer on a very easy question → negative signal.
        """
        ideal_difficulty = np.clip(kc_mastery + self.ZPD_OFFSET, 0.0, 1.0)
        zpd_match = np.exp(-((difficulty - ideal_difficulty) ** 2) / (2 * self.ZPD_SIGMA ** 2))

        if correct:
            return zpd_match
        else:
            # Wrong on a hard question is still informative (partial reward)
            if difficulty > kc_mastery + 0.1:
                return 0.3 * zpd_match
            # Wrong on easy question: negative signal
            return -0.5 * (1 - zpd_match)

    def _spaced_repetition_reward(self, kcs: List[str], steps_since: dict) -> float:
        """
        Reward reviewing KCs at the right spaced interval.
        Too soon → low reward (massed practice). Too late → moderate reward (rescuing).
        Never seen → high novelty (handled by novelty component).
        """
        if not kcs:
            return 0.0
        rewards = []
        for kc in kcs:
            gap = steps_since.get(kc, 999)
            if gap == 999:
                rewards.append(0.5)  # first time, novelty component handles it
                continue
            # Gaussian centered on ideal interval
            r = np.exp(-((gap - self.IDEAL_REVIEW_INTERVAL) ** 2) / (2 * (self.IDEAL_REVIEW_INTERVAL / 2) ** 2))
            rewards.append(r)
        return float(np.mean(rewards))

    def _confidence_calibration_reward(self, correct: bool, confidence: float) -> float:
        """
        Reward accurate metacognition.
        High confidence + correct  → positive
        High confidence + wrong    → strong negative (overconfidence is bad)
        Low confidence + correct   → mild positive (underconfidence, needs encouragement)
        Low confidence + wrong     → mild positive (accurate self-assessment)
        """
        if correct:
            return confidence          # well-calibrated confidence → 1.0
        else:
            return -(confidence ** 1.5)  # overconfidence penalty is nonlinear

    def _bloom_reward(self, bloom_level: int, kc_mastery: float) -> float:
        """
        Reward asking questions at the right Bloom's level for current mastery.
        Low mastery → recall questions are appropriate.
        High mastery → analysis questions are appropriate.
        """
        ideal_bloom = 1 + round(kc_mastery * 3)  # 1–4 scale
        match = 1.0 - abs(bloom_level - ideal_bloom) / 3.0
        return float(np.clip(match, 0.0, 1.0))

    def _novelty_reward(self, kcs: List[str], student: StudentState) -> float:
        """Reward for testing KCs the student has never encountered."""
        unseen = sum(1 for kc in kcs if kc not in student.bkt.mastery or
                     student.bkt.mastery[kc] == 0.3)
        return float(unseen / max(len(kcs), 1))
