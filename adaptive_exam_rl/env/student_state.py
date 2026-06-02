"""
Student knowledge state tracker using a simplified Bayesian Knowledge Tracing (BKT) model.
Maintains per-knowledge-component mastery probabilities and forgetting curves.
"""
import numpy as np
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional


@dataclass
class ResponseRecord:
    question_id: int
    topic: str
    knowledge_components: List[str]
    correct: bool
    time_taken: float    # seconds
    confidence: float    # 0.0–1.0 (self-reported or inferred)
    difficulty: float
    bloom_level: int
    timestamp: int       # step index


class BKTModel:
    """
    Bayesian Knowledge Tracing per knowledge component.
    Parameters are learned but start with reasonable priors.
    """
    def __init__(self):
        # BKT parameters per KC
        self.p_init   = defaultdict(lambda: 0.3)   # P(known at start)
        self.p_learn  = defaultdict(lambda: 0.15)  # P(learn after wrong)
        self.p_guess  = defaultdict(lambda: 0.2)   # P(correct | not known)
        self.p_slip   = defaultdict(lambda: 0.1)   # P(wrong | known)
        self.p_forget = defaultdict(lambda: 0.02)  # P(forget per step)

        # Current mastery beliefs
        self.mastery: Dict[str, float] = defaultdict(lambda: 0.3)

    def update(self, kc: str, correct: bool, steps_since_last: int = 1):
        """Update mastery belief after an observation."""
        p_m = self.mastery[kc]

        # Apply forgetting over elapsed steps
        p_m = p_m * (1 - self.p_forget[kc]) ** steps_since_last

        # Bayes update
        p_c_known    = 1 - self.p_slip[kc]
        p_c_unknown  = self.p_guess[kc]

        if correct:
            p_m_given_c = (p_c_known * p_m) / (p_c_known * p_m + p_c_unknown * (1 - p_m))
        else:
            p_nc_known   = self.p_slip[kc]
            p_nc_unknown = 1 - self.p_guess[kc]
            p_m_given_c  = (p_nc_known * p_m) / (p_nc_known * p_m + p_nc_unknown * (1 - p_m))

        # Learning transition
        self.mastery[kc] = p_m_given_c + (1 - p_m_given_c) * self.p_learn[kc]
        self.mastery[kc] = float(np.clip(self.mastery[kc], 0.01, 0.99))

    def get_mastery(self, kc: str) -> float:
        return self.mastery[kc]


class StudentState:
    """
    Full student state used as RL environment observation.
    Encodes: mastery per KC, recent performance, time patterns, confidence.
    """

    ALL_KCS = [
        "array_access", "array_insertion", "binary_search", "bubble_sort", "divide_and_conquer",
        "linked_list_ops", "cycle_detection", "two_pointer", "list_reversal", "pointer_manipulation",
        "bst_property", "tree_traversal", "tree_height", "binary_tree", "red_black_tree",
        "avl_tree", "balancing", "bst_counting", "combinatorics",
        "bfs", "graph_traversal", "dijkstra", "shortest_path", "bellman_ford",
        "bipartite", "graph_property", "kruskal", "union_find", "mst",
        "hamiltonian", "np_complete",
        "memoization", "dp_concept", "knapsack", "dp_complexity", "lcs", "dp_strings",
        "greedy_vs_dp", "algorithm_design", "matrix_chain", "dp_counting",
        "hash_table", "collision_resolution", "load_factor", "hash_performance", "time_complexity",
        "heapify", "heap_build", "heap_property", "heap_structure",
        "sorting_simulation", "algorithm_selection",
    ]

    TOPICS = ["Arrays", "Linked Lists", "Trees", "Graphs", "Dynamic Programming", "Hashing", "Heaps"]

    STATE_DIM = (
        len(ALL_KCS)       # mastery per KC
        + len(TOPICS)      # topic-level mastery (aggregated)
        + 5                # recent 5 correctness
        + 5                # recent 5 normalized times
        + 5                # recent 5 confidence
        + 5                # recent 5 difficulty
        + 3                # global stats: overall accuracy, avg time, avg confidence
        + 1                # current step (normalized)
    )

    def __init__(self, max_steps: int = 50):
        self.bkt = BKTModel()
        self.history: List[ResponseRecord] = []
        self.questions_seen = set()
        self.step = 0
        self.max_steps = max_steps
        self.recent_window = deque(maxlen=5)
        self._kc_index = {kc: i for i, kc in enumerate(self.ALL_KCS)}
        self._topic_index = {t: i for i, t in enumerate(self.TOPICS)}

    def record_response(self, record: ResponseRecord):
        self.history.append(record)
        self.questions_seen.add(record.question_id)
        self.recent_window.append(record)
        self.step += 1

        # Update BKT for each KC tested
        for kc in record.knowledge_components:
            steps_since = self._steps_since_last_kc(kc)
            self.bkt.update(kc, record.correct, steps_since)

    def _steps_since_last_kc(self, kc: str) -> int:
        for i, r in enumerate(reversed(self.history[:-1])):
            if kc in r.knowledge_components:
                return i + 1
        return self.step

    def topic_mastery(self, topic: str) -> float:
        topic_kcs = [kc for kc in self.ALL_KCS if self._kc_in_topic(kc, topic)]
        if not topic_kcs:
            return 0.3
        return float(np.mean([self.bkt.get_mastery(kc) for kc in topic_kcs]))

    def _kc_in_topic(self, kc: str, topic: str) -> bool:
        topic_kc_map = {
            "Arrays":            {"array_access", "array_insertion", "binary_search", "bubble_sort",
                                  "divide_and_conquer", "sorting_simulation", "algorithm_selection", "time_complexity"},
            "Linked Lists":      {"linked_list_ops", "cycle_detection", "two_pointer", "list_reversal", "pointer_manipulation"},
            "Trees":             {"bst_property", "tree_traversal", "tree_height", "binary_tree", "red_black_tree",
                                  "avl_tree", "balancing", "bst_counting", "combinatorics"},
            "Graphs":            {"bfs", "graph_traversal", "dijkstra", "shortest_path", "bellman_ford",
                                  "bipartite", "graph_property", "kruskal", "union_find", "mst",
                                  "hamiltonian", "np_complete"},
            "Dynamic Programming": {"memoization", "dp_concept", "knapsack", "dp_complexity", "lcs", "dp_strings",
                                    "greedy_vs_dp", "algorithm_design", "matrix_chain", "dp_counting"},
            "Hashing":           {"hash_table", "collision_resolution", "load_factor", "hash_performance"},
            "Heaps":             {"heapify", "heap_build", "heap_property", "heap_structure"},
        }
        return kc in topic_kc_map.get(topic, set())

    def to_vector(self) -> np.ndarray:
        vec = np.zeros(self.STATE_DIM, dtype=np.float32)
        idx = 0

        # KC mastery
        for kc in self.ALL_KCS:
            vec[idx] = self.bkt.get_mastery(kc)
            idx += 1

        # Topic mastery
        for topic in self.TOPICS:
            vec[idx] = self.topic_mastery(topic)
            idx += 1

        # Recent window (pad with 0.5 if empty)
        recent = list(self.recent_window)
        for i in range(5):
            if i < len(recent):
                vec[idx + i]      = float(recent[i].correct)
                vec[idx + 5 + i]  = min(recent[i].time_taken / 120.0, 1.0)
                vec[idx + 10 + i] = recent[i].confidence
                vec[idx + 15 + i] = recent[i].difficulty
            else:
                vec[idx + i]      = 0.5
                vec[idx + 5 + i]  = 0.5
                vec[idx + 10 + i] = 0.5
                vec[idx + 15 + i] = 0.5
        idx += 20

        # Global stats
        if self.history:
            vec[idx]     = np.mean([r.correct for r in self.history])
            vec[idx + 1] = min(np.mean([r.time_taken for r in self.history]) / 120.0, 1.0)
            vec[idx + 2] = np.mean([r.confidence for r in self.history])
        else:
            vec[idx:idx+3] = [0.5, 0.5, 0.5]
        idx += 3

        # Normalized step
        vec[idx] = self.step / self.max_steps

        return vec

    def get_kc_mastery_dict(self) -> Dict[str, float]:
        return {kc: self.bkt.get_mastery(kc) for kc in self.ALL_KCS}

    def overall_mastery(self) -> float:
        return float(np.mean([self.bkt.get_mastery(kc) for kc in self.ALL_KCS]))

    def weakest_topic(self) -> str:
        scores = {t: self.topic_mastery(t) for t in self.TOPICS}
        return min(scores, key=scores.get)

    def strongest_topic(self) -> str:
        scores = {t: self.topic_mastery(t) for t in self.TOPICS}
        return max(scores, key=scores.get)
