import networkx as nx
import math
from typing import List, Dict, Any, Tuple

class GARSEngine:
    def __init__(self, knowledge_graph: nx.Graph, k_rrf: int = 60, beta: float = 1.0, gamma: float = 0.5, alpha: float = 0.5):
        """
        Initializes the GARS Engine with a Knowledge Graph and tunable hyperparameters.

        Args:
            knowledge_graph: A networkx Graph representing the Knowledge Graph.
            k_rrf: The constant k for Reciprocal Rank Fusion (default 60).
            beta: Weight for the Shortest Path component in Structural Score.
            gamma: Weight for the Centrality component in Structural Score.
            alpha: Weight for the final fusion (alpha * RRF + (1-alpha) * Structural).
        """
        self.kg = knowledge_graph
        self.k_rrf = k_rrf
        self.beta = beta
        self.gamma = gamma
        self.alpha = alpha

        # Pre-calculate centrality if the graph is static,
        # but in a dynamic system this might be done periodically.
        # We'll calculate it on demand or cache it for the PoC.
        self._centrality_cache = {}

    def calculate_rrf_score(self, candidates: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        Calculates RRF Score for a list of candidates.

        Candidates is a list of dicts, where each dict contains:
            - 'id': Node ID
            - 'ranks': List of integers representing ranks from different retrieval methods.
              e.g., [lexical_rank, semantic_rank]

        Returns:
            Dictionary mapping candidate_id -> rrf_score
        """
        scores = {}
        for cand in candidates:
            cid = cand['id']
            ranks = cand.get('ranks', [])
            score = 0.0
            for r in ranks:
                # Rank is 1-based usually. If 0-based, add 1. Assuming input is 1-based.
                score += 1.0 / (r + self.k_rrf)
            scores[cid] = score
        return scores

    def get_centrality(self, node_id: str) -> float:
        """
        Returns Betweenness Centrality for a node.
        In a real production system (Neo4j), this is pre-calculated.
        Here we use networkx.
        """
        if not self._centrality_cache:
            # Calculate for all nodes
            self._centrality_cache = nx.betweenness_centrality(self.kg)
        return self._centrality_cache.get(node_id, 0.0)

    def calculate_structural_score(self, candidates: List[str], query_entities: List[str]) -> Dict[str, float]:
        """
        Calculates Structural Proximity and Centrality Score.

        Equation: Sum(beta / (path_dist + epsilon)) + gamma * centrality
        """
        scores = {}
        epsilon = 1e-6 # Small constant to prevent division by zero

        for cand_id in candidates:
            if cand_id not in self.kg:
                scores[cand_id] = 0.0
                continue

            proximity_score = 0.0

            # Sum proximity to all query entities
            for q_ent in query_entities:
                if q_ent not in self.kg:
                    continue

                try:
                    # Using Dijkstra's for weighted shortest path
                    # Assuming edges have 'weight' attribute. If not, defaults to 1.
                    dist = nx.shortest_path_length(self.kg, source=q_ent, target=cand_id, weight='weight')
                except nx.NetworkXNoPath:
                    dist = float('inf')

                if dist != float('inf'):
                    proximity_score += self.beta / (dist + epsilon)

            centrality = self.get_centrality(cand_id)
            final_struct_score = proximity_score + (self.gamma * centrality)
            scores[cand_id] = final_struct_score

        return scores

    def normalize_scores(self, scores: Dict[str, float]) -> Dict[str, float]:
        """
        Min-Max normalization to [0, 1].
        """
        if not scores:
            return {}

        vals = list(scores.values())
        min_v = min(vals)
        max_v = max(vals)
        range_v = max_v - min_v

        normalized = {}
        for k, v in scores.items():
            if range_v == 0:
                normalized[k] = 0.0 # Or 1.0 if all are same? Usually 0 or 0.5. Let's say 0.
            else:
                normalized[k] = (v - min_v) / range_v
        return normalized

    def calculate_final_gars_score(self,
                                 candidates: List[Dict[str, Any]],
                                 query_entities: List[str]) -> List[Dict[str, Any]]:
        """
        Orchestrates the GARS scoring pipeline.

        Returns list of candidates sorted by GARS Score.
        """
        candidate_ids = [c['id'] for c in candidates]

        # 1. RRF
        rrf_raw = self.calculate_rrf_score(candidates)
        rrf_norm = self.normalize_scores(rrf_raw)

        # 2. Structural
        struct_raw = self.calculate_structural_score(candidate_ids, query_entities)
        struct_norm = self.normalize_scores(struct_raw)

        # 3. Fusion
        results = []
        for cand in candidates:
            cid = cand['id']
            r_score = rrf_norm.get(cid, 0.0)
            s_score = struct_norm.get(cid, 0.0)

            gars = (self.alpha * r_score) + ((1 - self.alpha) * s_score)

            # Enrich candidate dict with details (optional but helpful)
            new_cand = cand.copy()
            new_cand['rrf_score_raw'] = rrf_raw.get(cid, 0.0)
            new_cand['rrf_score_norm'] = r_score
            new_cand['struct_score_raw'] = struct_raw.get(cid, 0.0)
            new_cand['struct_score_norm'] = s_score
            new_cand['gars_score'] = gars
            results.append(new_cand)

        # Sort desc
        results.sort(key=lambda x: x['gars_score'], reverse=True)
        return results
