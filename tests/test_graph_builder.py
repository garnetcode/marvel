import unittest
import networkx as nx
from src.graph_builder import KnowledgeGraphBuilder

class TestGraphBuilder(unittest.TestCase):
    def setUp(self):
        self.builder = KnowledgeGraphBuilder()

    def test_chunking(self):
        text = "This is sentence one. This is sentence two. This is sentence three. This is sentence four."
        chunks = self.builder.chunker.chunk_text(text, window_size=2)
        # 1: 1, 2
        # 2: 2, 3
        # 3: 3, 4
        self.assertEqual(len(chunks), 3)

    def test_entity_extraction(self):
        text = "Apple was founded by Steve Jobs."
        nodes, edges = self.builder.extractor.extract(text)

        node_ids = [n[0] for n in nodes]
        self.assertIn("apple", node_ids)
        self.assertIn("steve jobs", node_ids)

    def test_relation_extraction(self):
        text = "Steve Jobs founded Apple."
        nodes, edges = self.builder.extractor.extract(text)

        found_relation = False
        for src, tgt, rel in edges:
            if src == "steve jobs" and tgt == "apple" and rel == "found":
                found_relation = True
                break
        self.assertTrue(found_relation, "Should detect (steve jobs, apple, found)")

    def test_noun_chunk_extraction(self):
        # "engineers" is a concept, not a named entity.
        text = "Software engineers write code."
        # "Software engineers" -> nsubj, "code" -> dobj.
        nodes, edges = self.builder.extractor.extract(text)
        node_ids = [n[0] for n in nodes]

        # Should catch 'software engineers' or 'code' as CONCEPTs
        self.assertIn("software engineers", node_ids)
        self.assertIn("code", node_ids)

        # Should find edge
        found = any(src == "software engineers" and tgt == "code" and rel == "write" for src, tgt, rel in edges)
        self.assertTrue(found)

    def test_process_complex_text(self):
        # Updated test text with known entities and clear structure
        # "Microsoft" (ORG), "Bill Gates" (PERSON), "software" (CONCEPT)
        text = "Bill Gates founded Microsoft. Microsoft develops software."
        self.builder.process_document(text)

        g = self.builder.graph

        # Check Nodes
        self.assertTrue(g.has_node("bill gates"))
        self.assertTrue(g.has_node("microsoft"))
        self.assertTrue(g.has_node("software"))

        # Check Edges
        # (bill gates, microsoft, found)
        self.assertTrue(g.has_edge("bill gates", "microsoft"))
        # (microsoft, software, develop)
        self.assertTrue(g.has_edge("microsoft", "software"))

if __name__ == '__main__':
    unittest.main()
