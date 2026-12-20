import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from paper import is_research_paper, read_pages, search

ROOT = Path(__file__).parent
QUESTION = "How many labels did the team review?"


class PaperTests(unittest.TestCase):
    def test_sections(self):
        self.assertFalse(is_research_paper(["Shopping list and notes"]))
        self.assertTrue(is_research_paper(["Abstract Introduction Results"]))

    def test_sections_across_document(self):
        pages = [
            "I. Introduction. The paper presents numerical results.",
            "System model and analysis.",
            "Coverage fraction discussion.",
            "V. Conclusion. References.",
        ]
        self.assertTrue(is_research_paper(pages))

    def test_extraction_and_ranking(self):
        pages = read_pages((ROOT / "sample.pdf").read_bytes())
        self.assertEqual(len(pages), 2)
        _, page, passage = search(pages, QUESTION)[0]
        self.assertEqual(page, 2)
        self.assertIn("240 labels", passage)

    def test_no_match(self):
        self.assertEqual(search(["Introduction"], "volcano"), [])

    def test_preview(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=12)
        app.text_input[0].set_value(QUESTION).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.subheader[0].value, "Page 2")
        self.assertIn("240 labels", app.text[0].value)
        app.checkbox[0].uncheck().run()
        self.assertFalse(app.text)
        self.assertFalse(app.exception)
