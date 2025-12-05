import spacy
import networkx as nx
from typing import List, Tuple, Dict, Set

class TextChunker:
    """
    Splits text into manageable chunks.
    For this implementation, we use sentence-based chunking.
    """
    def __init__(self, nlp):
        self.nlp = nlp

    def chunk_text(self, text: str, window_size: int = 3) -> List[str]:
        """
        Splits text into sliding windows of sentences.
        Args:
            text: Raw input text.
            window_size: Number of sentences per chunk.
        """
        doc = self.nlp(text)
        sentences = [sent.text.strip() for sent in doc.sents]
        chunks = []
        if not sentences:
            return chunks

        # Simple sliding window
        for i in range(0, len(sentences), 1): # Stride 1 for maximum overlap context
            chunk = " ".join(sentences[i:i + window_size])
            chunks.append(chunk)
            if i + window_size >= len(sentences):
                break
        return chunks

class GraphExtractor:
    """
    Extracts Entities and Relations from text chunks using SpaCy.
    """
    def __init__(self, nlp):
        self.nlp = nlp

    def extract(self, text_chunk: str) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str, str]]]:
        """
        Returns:
            nodes: List of (entity_id, type)
            edges: List of (source_id, target_id, relation_type)
        """
        doc = self.nlp(text_chunk)
        nodes = set()
        edges = set()

        # 1. Extract Entities (Nodes)
        relevant_types = {"PERSON", "ORG", "GPE", "PRODUCT", "EVENT", "WORK_OF_ART"}

        ent_map = {} # Map token index to entity id

        # A. Named Entities
        for ent in doc.ents:
            if ent.label_ in relevant_types:
                node_id = ent.text.lower()
                nodes.add((node_id, ent.label_))
                for token in ent:
                    ent_map[token.i] = node_id

        # B. Noun Chunks (Concepts) - Fallback for robustness
        # If a noun chunk is not part of a named entity, we can treat it as a 'CONCEPT' node.
        # This helps capture things like "electric cars" or "software engineer".
        for chunk in doc.noun_chunks:
            # Check if any token in chunk is already in a Named Entity
            is_named = False
            for token in chunk:
                if token.i in ent_map:
                    is_named = True
                    break

            if not is_named:
                # Clean the chunk text
                chunk_text = chunk.text.lower().strip()
                # Heuristic: exclude pronouns or very short words
                if chunk.root.pos_ != "PRON" and len(chunk_text) > 2:
                    nodes.add((chunk_text, "CONCEPT"))
                    for token in chunk:
                        ent_map[token.i] = chunk_text


        # 2. Extract Relations (Edges) - Subject-Verb-Object Heuristic
        for token in doc:
            if token.dep_ in ("nsubj", "nsubjpass"): # Subject
                subject_node = self._find_entity_for_token(token, ent_map)

                if subject_node:
                    verb = token.head
                    relation = verb.lemma_

                    # Find object connected to this verb
                    for child in verb.children:
                        if child.dep_ in ("dobj", "attr", "pobj"):
                            object_node = self._find_entity_for_token(child, ent_map)

                            # Avoid self-loops or empty objects
                            if object_node and object_node != subject_node:
                                edges.add((subject_node, object_node, relation))

        return list(nodes), list(edges)

    def _find_entity_for_token(self, token, ent_map):
        """Helper to check if a token belongs to a known entity."""
        if token.i in ent_map:
            return ent_map[token.i]
        return None

class KnowledgeGraphBuilder:
    def __init__(self, graph: nx.Graph = None):
        if graph is None:
            self.graph = nx.Graph()
        else:
            self.graph = graph

        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            from spacy.lang.en import English
            self.nlp = English()
            self.nlp.add_pipe('sentencizer')

        self.chunker = TextChunker(self.nlp)
        self.extractor = GraphExtractor(self.nlp)

    def process_document(self, text: str):
        """
        Main pipeline: Text -> Chunks -> Extraction -> Graph Update
        """
        chunks = self.chunker.chunk_text(text)

        for chunk in chunks:
            nodes, edges = self.extractor.extract(chunk)

            # Update Graph Nodes
            for node_id, node_type in nodes:
                if not self.graph.has_node(node_id):
                    self.graph.add_node(node_id, type=node_type, frequency=1)
                else:
                    self.graph.nodes[node_id]['frequency'] += 1

            # Update Graph Edges
            for src, tgt, rel in edges:
                if self.graph.has_edge(src, tgt):
                    # Reinforce existing edge
                    data = self.graph[src][tgt]
                    data['strength'] = data.get('strength', 1) + 1
                    data['weight'] = 1.0 / data['strength']
                    relations = data.get('relations', set())
                    relations.add(rel)
                    data['relations'] = relations
                else:
                    self.graph.add_edge(src, tgt, weight=1.0, strength=1, relations={rel})

    def get_graph(self):
        return self.graph
