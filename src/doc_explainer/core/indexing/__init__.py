"""Embed the content and store it: vectors for retrieval, the structure graph for navigation."""
from .chunker import chunk_structure, embedding_text
from .embedder import SentenceTransformerEmbedder, pick_device
from .indexer import Indexer, IndexReport
from .onnx_embedder import EmbeddingModelError, OnnxEmbedder
from .stores import JsonContentStore, NodeRow, SqliteStructureStore
from .vector import ChromaVectorIndex

__all__ = ["chunk_structure", "embedding_text", "SentenceTransformerEmbedder", "pick_device", "OnnxEmbedder", "EmbeddingModelError", "Indexer", "IndexReport",
           "JsonContentStore", "NodeRow", "SqliteStructureStore", "ChromaVectorIndex"]
