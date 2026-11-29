import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rag.context import SITUATE_PROMPT, inbound_contexts, support
from rag.data import Passage, load_passages
from rag.index import VectorIndex
from rag.sparse import BM25Index

CORPUS = [
    Passage("Pride and Prejudice", "A novel. It was written by Jane Austen in 1813."),
    Passage("Jane Austen", "An English novelist."),
    Passage("Emma", "Emma is a comic novel by Jane Austen."),
    Passage("Charles Dickens", "A Victorian writer."),
]


class ContextTests(unittest.TestCase):
    def test_inbound_sentences_describe_the_mentioned_passage(self):
        contexts = dict(zip((p.title for p in CORPUS), inbound_contexts(CORPUS)))
        self.assertEqual(
            contexts["Jane Austen"],
            "Mentioned in: Emma: Emma is a comic novel by Jane Austen. | "
            "Pride and Prejudice: It was written by Jane Austen in 1813.",
        )
        self.assertEqual(contexts["Charles Dickens"], "")

    def test_context_ignores_corpus_order(self):
        # Corpus order groups paragraphs by question row; it must not leak.
        shuffled = CORPUS[:]
        random.Random(0).shuffle(shuffled)
        expected = dict(zip((p.title for p in CORPUS), inbound_contexts(CORPUS)))
        self.assertEqual(
            dict(zip((p.title for p in shuffled), inbound_contexts(shuffled))), expected
        )

    def test_sources_are_capped_and_titles_with_periods_do_not_crash(self):
        passages = [Passage("St. Louis", "A city."), Passage("Zoo", "Near St. Louis. Big.")]
        passages += [Passage(f"S{i}", "Visited St. Louis.") for i in range(5)]
        context = inbound_contexts(passages, max_sources=2)[0]
        self.assertEqual(context.count(" | "), 1)
        self.assertTrue(context.startswith("Mentioned in: S0: "))

    def test_context_uses_no_question_answer_or_supporting_facts(self):
        row = {
            "id": "q",
            "question": "Which zebra-question asked this?",
            "answer": "Quokka-answer",
            "supporting_facts": {"title": ["Alpha Work", "Beta Person"], "sent_id": [0, 0]},
            "context": {
                "title": ["Alpha Work", "Beta Person"],
                "sentences": [["Made by Beta Person."], ["Born 1962."]],
            },
        }
        with patch("rag.data._iter_rows", return_value=iter([row])):
            passages = load_passages(limit=1)
        joined = " ".join(inbound_contexts(passages))
        self.assertEqual(joined.strip(), "Mentioned in: Alpha Work: Made by Beta Person.")

    def test_context_is_indexed_but_not_part_of_identity_or_reranker_text(self):
        plain, enriched = Passage("T", "Body."), Passage("T", "Body.", "Mentioned in: X")
        self.assertEqual(plain, enriched)
        self.assertEqual(enriched.to_document(), "T. Body.")
        self.assertEqual(enriched.to_index_text(), "T. Body.\nMentioned in: X")
        passages = [Passage("A", "alpha"), Passage("B", "beta", "Mentioned in: Zanzibarian")]
        passages.append(Passage("C", "gamma"))
        index = VectorIndex.build(np.eye(3, dtype=np.float32), passages)
        self.assertEqual(BM25Index(index).search("Zanzibarian", 1)[0].passage.title, "B")
        with tempfile.TemporaryDirectory() as directory:
            index.save(Path(directory))
            loaded = VectorIndex.load(Path(directory)).passages
        self.assertEqual([p.context for p in loaded], ["", "Mentioned in: Zanzibarian", ""])

    def test_support_flags_words_missing_from_the_source(self):
        document = "Jane Austen was an English novelist who wrote Emma."
        self.assertEqual(support("A novelist who wrote Emma, born English", document), 1.0)
        self.assertEqual(support("A painter born in France in 1900", document), 0.0)
        self.assertEqual(support("", document), 1.0)

    def test_situate_prompt_holds_only_document_and_chunk(self):
        prompt = SITUATE_PROMPT.format(document="DOC", chunk="CHUNK")
        self.assertIn("<document>\nDOC\n</document>", prompt)
        self.assertIn("<chunk>\nCHUNK\n</chunk>", prompt)


if __name__ == "__main__":
    unittest.main()
