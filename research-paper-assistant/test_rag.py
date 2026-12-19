"""Integration test with local PDF parsing and Chroma, without external requests."""
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch


@unittest.skipUnless(find_spec("langchain_chroma"), "Install requirements.txt for AI components")
class RetrievalTests(unittest.TestCase):
    def test_isolation_and_prompt(self):
        import rag
        from langchain_core.embeddings import DeterministicFakeEmbedding
        from langchain_core.runnables import RunnableLambda

        pdf = Path(__file__).with_name("sample.pdf").read_bytes()
        embeddings = DeterministicFakeEmbedding(size=16)
        with patch.object(rag, "get_embedding_model", return_value=embeddings):
            first, pages, chunks = rag.build_retriever(pdf)
            self.addCleanup(first.delete_collection)
            second, _, _ = rag.build_retriever(pdf)
            self.addCleanup(second.delete_collection)
        self.assertEqual((pages, chunks), (2, 2))
        self.assertEqual(len(first.get()["ids"]), 2)

        def echo_prompt(prompt):
            return prompt.to_string()

        with patch.object(rag, "ChatGroq", return_value=RunnableLambda(echo_prompt)):
            prompt, sources = rag.answer(second, "How many?", [], "mock")
        self.assertIn("[p. 2]", prompt)
        self.assertIn("240 labels", prompt)
        self.assertEqual({p for p, _ in sources}, {1, 2})
