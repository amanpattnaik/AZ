"""
Question bank with metadata for adaptive sequencing.
Each question has knowledge components (KCs), difficulty, and topic tags.
"""
from dataclasses import dataclass, field
from typing import List, Dict
import random


@dataclass
class Question:
    id: int
    text: str
    options: Dict[str, str]          # {"A": "...", "B": "...", ...}
    correct_answer: str
    topic: str
    knowledge_components: List[str]  # fine-grained skills this Q tests
    difficulty: float                # 0.0 (easy) to 1.0 (hard)
    bloom_level: int                 # 1=recall, 2=understand, 3=apply, 4=analyze


def build_question_bank() -> List[Question]:
    """
    Sample question bank covering Data Structures & Algorithms.
    Real deployments would load from a database.
    """
    questions = [
        # ── Arrays ──────────────────────────────────────────────────────────
        Question(1, "What is the time complexity of accessing an element by index in an array?",
                 {"A": "O(1)", "B": "O(n)", "C": "O(log n)", "D": "O(n²)"},
                 "A", "Arrays", ["array_access", "time_complexity"], 0.1, 1),

        Question(2, "Given a sorted array, what is the best algorithm to search for an element?",
                 {"A": "Linear search", "B": "Binary search", "C": "Jump search", "D": "Interpolation search"},
                 "B", "Arrays", ["binary_search", "algorithm_selection"], 0.2, 2),

        Question(3, "What is the worst-case time complexity of insertion in an unsorted array at position k?",
                 {"A": "O(1)", "B": "O(k)", "C": "O(n)", "D": "O(n log n)"},
                 "C", "Arrays", ["array_insertion", "time_complexity"], 0.3, 2),

        Question(4, "An array stores elements [3,1,4,1,5,9,2,6]. After one pass of bubble sort, what is the last element?",
                 {"A": "6", "B": "9", "C": "2", "D": "3"},
                 "B", "Arrays", ["bubble_sort", "sorting_simulation"], 0.5, 3),

        Question(5, "You need to find the median of two sorted arrays of size m and n. What is the optimal time complexity?",
                 {"A": "O(m+n)", "B": "O(log(m+n))", "C": "O(m·n)", "D": "O(min(m,n))"},
                 "B", "Arrays", ["binary_search", "divide_and_conquer"], 0.85, 4),

        # ── Linked Lists ─────────────────────────────────────────────────────
        Question(6, "In a singly linked list, what is the time complexity of insertion at the head?",
                 {"A": "O(n)", "B": "O(log n)", "C": "O(1)", "D": "O(n²)"},
                 "C", "Linked Lists", ["linked_list_ops", "time_complexity"], 0.15, 1),

        Question(7, "How do you detect a cycle in a linked list efficiently?",
                 {"A": "Hash set", "B": "Floyd's algorithm", "C": "Sort and compare", "D": "Both A and B"},
                 "D", "Linked Lists", ["cycle_detection", "two_pointer"], 0.45, 3),

        Question(8, "What is the minimum number of pointers needed to reverse a singly linked list in-place?",
                 {"A": "1", "B": "2", "C": "3", "D": "4"},
                 "C", "Linked Lists", ["list_reversal", "pointer_manipulation"], 0.55, 3),

        Question(9, "In a doubly linked list with n nodes, deleting a node when you have a pointer to it takes:",
                 {"A": "O(n)", "B": "O(log n)", "C": "O(1)", "D": "O(n²)"},
                 "C", "Linked Lists", ["linked_list_ops", "time_complexity"], 0.25, 2),

        # ── Trees ────────────────────────────────────────────────────────────
        Question(10, "What traversal of a BST produces elements in sorted order?",
                 {"A": "Preorder", "B": "Postorder", "C": "Inorder", "D": "Level-order"},
                 "C", "Trees", ["bst_property", "tree_traversal"], 0.2, 1),

        Question(11, "What is the height of a complete binary tree with n nodes?",
                 {"A": "O(n)", "B": "O(log n)", "C": "O(√n)", "D": "O(n log n)"},
                 "B", "Trees", ["tree_height", "binary_tree"], 0.3, 2),

        Question(12, "In a Red-Black tree, inserting a node may require at most how many rotations?",
                 {"A": "O(log n)", "B": "O(n)", "C": "2", "D": "1"},
                 "C", "Trees", ["red_black_tree", "balancing"], 0.75, 4),

        Question(13, "What property distinguishes an AVL tree from a plain BST?",
                 {"A": "Allows duplicate keys", "B": "Balance factor ≤ 1 at every node", "C": "Always complete", "D": "Red and black nodes"},
                 "B", "Trees", ["avl_tree", "balancing"], 0.6, 2),

        Question(14, "The number of structurally distinct BSTs with n keys is given by:",
                 {"A": "n!", "B": "2^n", "C": "Catalan number C(n)", "D": "Fibonacci(n)"},
                 "C", "Trees", ["bst_counting", "combinatorics"], 0.9, 4),

        # ── Graphs ───────────────────────────────────────────────────────────
        Question(15, "Which data structure does BFS use internally?",
                 {"A": "Stack", "B": "Queue", "C": "Heap", "D": "Set"},
                 "B", "Graphs", ["bfs", "graph_traversal"], 0.15, 1),

        Question(16, "Dijkstra's algorithm fails when edge weights are:",
                 {"A": "Fractional", "B": "Negative", "C": "Greater than 1000", "D": "Zero"},
                 "B", "Graphs", ["dijkstra", "shortest_path"], 0.35, 2),

        Question(17, "What is the time complexity of Bellman-Ford?",
                 {"A": "O(V log V)", "B": "O(E log V)", "C": "O(V·E)", "D": "O(V²)"},
                 "C", "Graphs", ["bellman_ford", "shortest_path"], 0.55, 3),

        Question(18, "A graph is bipartite if and only if it contains no:",
                 {"A": "Self-loops", "B": "Odd-length cycles", "C": "Parallel edges", "D": "Bridges"},
                 "B", "Graphs", ["bipartite", "graph_property"], 0.65, 3),

        Question(19, "In Kruskal's MST algorithm, the Union-Find data structure is used to:",
                 {"A": "Sort edges by weight", "B": "Detect cycles", "C": "Find shortest path", "D": "Count components"},
                 "B", "Graphs", ["kruskal", "union_find", "mst"], 0.7, 3),

        Question(20, "What does it mean for a graph to have a Hamiltonian cycle?",
                 {"A": "Every edge visited once", "B": "Every vertex visited once and returns to start", "C": "Minimum spanning tree", "D": "No cycles"},
                 "B", "Graphs", ["hamiltonian", "np_complete"], 0.8, 4),

        # ── Dynamic Programming ──────────────────────────────────────────────
        Question(21, "Memoization is a technique in dynamic programming that:",
                 {"A": "Solves problems bottom-up", "B": "Caches overlapping subproblem results", "C": "Uses greedy choices", "D": "Reduces space to O(1)"},
                 "B", "Dynamic Programming", ["memoization", "dp_concept"], 0.25, 2),

        Question(22, "The 0/1 Knapsack problem with n items and capacity W has DP time complexity:",
                 {"A": "O(n log n)", "B": "O(nW)", "C": "O(n²)", "D": "O(2^n)"},
                 "B", "Dynamic Programming", ["knapsack", "dp_complexity"], 0.45, 3),

        Question(23, "Longest Common Subsequence of strings of length m and n has complexity:",
                 {"A": "O(m+n)", "B": "O(m·n)", "C": "O(m log n)", "D": "O(2^(m+n))"},
                 "B", "Dynamic Programming", ["lcs", "dp_strings"], 0.5, 3),

        Question(24, "Which of these problems CANNOT be solved optimally with greedy?",
                 {"A": "Activity selection", "B": "Fractional knapsack", "C": "0/1 knapsack", "D": "Huffman coding"},
                 "C", "Dynamic Programming", ["greedy_vs_dp", "algorithm_design"], 0.65, 4),

        Question(25, "Matrix chain multiplication: the number of ways to parenthesize n matrices is:",
                 {"A": "n!", "B": "Catalan(n-1)", "C": "2^n", "D": "n^2"},
                 "B", "Dynamic Programming", ["matrix_chain", "dp_counting"], 0.85, 4),

        # ── Hashing ──────────────────────────────────────────────────────────
        Question(26, "Average case time complexity of lookup in a hash table is:",
                 {"A": "O(n)", "B": "O(log n)", "C": "O(1)", "D": "O(√n)"},
                 "C", "Hashing", ["hash_table", "time_complexity"], 0.1, 1),

        Question(27, "Chaining vs open addressing: which uses extra memory outside the table?",
                 {"A": "Open addressing", "B": "Chaining", "C": "Both equally", "D": "Neither"},
                 "B", "Hashing", ["collision_resolution", "hash_table"], 0.35, 2),

        Question(28, "The load factor α = n/m. Performance degrades significantly when α exceeds:",
                 {"A": "0.25", "B": "0.5", "C": "0.75", "D": "1.0"},
                 "C", "Hashing", ["load_factor", "hash_performance"], 0.55, 3),

        # ── Heaps ────────────────────────────────────────────────────────────
        Question(29, "What is the time complexity of building a heap from n unsorted elements?",
                 {"A": "O(n log n)", "B": "O(n)", "C": "O(log n)", "D": "O(n²)"},
                 "B", "Heaps", ["heapify", "heap_build"], 0.6, 3),

        Question(30, "In a min-heap, the second smallest element is always located:",
                 {"A": "At index 2", "B": "Among the children of the root", "C": "At the last level", "D": "At a fixed position"},
                 "B", "Heaps", ["heap_property", "heap_structure"], 0.5, 3),
    ]
    return questions
