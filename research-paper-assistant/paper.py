"""Local text extraction and passage search. No external services required."""
import re
from io import BytesIO

from pypdf import PdfReader


class InvalidResearchPaperError(ValueError):
    """Raised when an uploaded PDF does not appear to be a research paper."""


def is_research_paper(pages):
    combined_text = " ".join(page[:2000] for page in pages[:3]).lower()
    research_keywords = (
        "abstract",
        "keywords",
        "introduction",
        "objectives",
        "scope",
        "methodology",
        "results",
        "conclusion",
        "acknowledgement",
        "references",
    )
    return sum(keyword in combined_text for keyword in research_keywords) >= 3


def read_pages(content):
    reader = PdfReader(BytesIO(content))
    pages = [page.extract_text() or "" for page in reader.pages]
    if not any(text.strip() for text in pages):
        raise ValueError("No readable text. Scanned pages require OCR first.")
    if not is_research_paper(pages):
        raise InvalidResearchPaperError(
            "Expected research sections such as Abstract, Introduction and Results."
        )
    return pages


def search(pages, question):
    """Rank overlapping windows by the number of distinct matching words."""
    stop = set("what which how did the that are for was were this does and from".split())

    def words(text):
        tokens = set(re.findall(r"\b\w{3,}\b", text.lower())) - stop
        return {w[:-2] if len(w) > 5 and w.endswith("ed") else w for w in tokens}

    query = words(question)
    hits = []
    for number, text in enumerate(pages, 1):
        for start in range(0, len(text), 700):
            passage = text[start:start + 850]
            score = len(query & words(passage))
            if score:
                hits.append((score, number, passage))
    hits.sort(key=lambda item: (-item[0], -sum(item[2].lower().count(w) for w in query)))
    return hits[:3]
