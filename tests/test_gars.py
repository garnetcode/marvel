import unittest
import networkx as nx
from src.gars_engine import GARSEngine

class TestGARSEngine(unittest.TestCase):
    def setUp(self):
        # Create a mock knowledge graph
        # Structure:
        # A --(1)-- B --(1)-- C
        # |         |
        # (1)       (1)
        # |         |
        # D --(1)-- E

        self.graph = nx.Graph()
        # Adding edges with weights (as per DCAG "stick together" principle, lower weight = stronger link)
        # But wait, typically weight in shortest path is "cost" (distance).
        # Text says: "Weighted Shortest Path Distance... lower (closer) path cost".
        # So "Stick Together" means LOWER weight/distance.

        self.graph.add_edge("A", "B", weight=1.0)
        self.graph.add_edge("B", "C", weight=1.0)
        self.graph.add_edge("A", "D", weight=1.0)
        self.graph.add_edge("B", "E", weight=1.0)
        self.graph.add_edge("D", "E", weight=1.0)

        # Central node here is likely B or E.

        self.engine = GARSEngine(self.graph, k_rrf=60, beta=1.0, gamma=0.5, alpha=0.5)

    def test_rrf_calculation(self):
        # Candidate 1: Rank 1 in Lexical, Rank 5 in Semantic
        # Candidate 2: Rank 2 in Lexical, Rank 2 in Semantic
        candidates = [
            {'id': 'C1', 'ranks': [1, 5]},
            {'id': 'C2', 'ranks': [2, 2]}
        ]
        scores = self.engine.calculate_rrf_score(candidates)

        # C1 = 1/(1+60) + 1/(5+60) = 1/61 + 1/65 = 0.01639 + 0.01538 = 0.03177
        # C2 = 1/(2+60) + 1/(2+60) = 2/62 = 0.03225
        # C2 should be higher
        self.assertTrue(scores['C2'] > scores['C1'])
        print(f"RRF Scores: {scores}")

    def test_structural_score_proximity(self):
        # Query Entity is "A".
        # "B" is distance 1 from A.
        # "C" is distance 2 from A.
        # "D" is distance 1 from A.
        query_entities = ["A"]
        candidates = ["B", "C", "D"]

        scores = self.engine.calculate_structural_score(candidates, query_entities)

        # Proximity component: beta / (dist + epsilon)
        # B: 1/1 = 1
        # C: 1/2 = 0.5
        # D: 1/1 = 1

        # Centrality component will affect tie-breaking.
        # Let's check pure proximity logic roughly holds (B > C)
        self.assertTrue(scores["B"] > scores["C"])

    def test_normalization(self):
        raw = {'A': 10.0, 'B': 20.0, 'C': 30.0}
        norm = self.engine.normalize_scores(raw)
        self.assertAlmostEqual(norm['A'], 0.0)
        self.assertAlmostEqual(norm['B'], 0.5)
        self.assertAlmostEqual(norm['C'], 1.0)

    def test_full_pipeline(self):
        # Query: "Tell me about A" -> Entity "A"
        query_entities = ["A"]

        # Candidates retrieved by vector search:
        # 1. "B" (Lexical: 1, Semantic: 2) - Directly connected to A
        # 2. "C" (Lexical: 2, Semantic: 3) - 2 hops from A
        # 3. "Z" (Lexical: 3, Semantic: 1) - Not in graph (isolated node or missing)

        candidates = [
            {'id': 'B', 'ranks': [1, 2]},
            {'id': 'C', 'ranks': [2, 3]},
            {'id': 'Z', 'ranks': [3, 1]} # High semantic relevance, but no structure
        ]

        # Z needs to be in graph to calculate score, otherwise 0 structural.
        # Let's add Z as isolated node
        self.graph.add_node("Z")
        # Re-init engine to clear caches if any (though cache is lazy)
        self.engine = GARSEngine(self.graph)

        results = self.engine.calculate_final_gars_score(candidates, query_entities)

        top_candidate = results[0]
        print("\nFull Pipeline Results:")
        for r in results:
            print(f"ID: {r['id']}, GARS: {r['gars_score']:.4f} (RRF_Norm: {r['rrf_score_norm']:.2f}, Struct_Norm: {r['struct_score_norm']:.2f})")

        # Expect B to win because it has good ranks AND high structural proximity.
        # Z has good ranks but 0 structural score (isolated).
        # C has lower ranks and lower structural score.
        self.assertEqual(top_candidate['id'], 'B')

if __name__ == '__main__':
    unittest.main()
