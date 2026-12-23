import re
import zlib

import numpy as np
import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda

from backend.library import Library
from backend.models import (
    DiagramSolution, DiagramSolutions, DraftDiagramQuestion, DraftDiagramQuiz, DraftQuestion,
    DraftQuiz, PassageGrade, SearchQueries, Solution, Solutions,
)

PAGES = {
    "1.1 Evaporation": "Evaporation is the change of a liquid into vapour below its boiling point. "
    "It causes cooling because the particles absorb heat from the surroundings.",
    "1.2 Sublimation": "Sublimation is the direct change of a solid into gas without passing through "
    "the liquid state. Solid carbon dioxide is known as dry ice.",
}


def make_pdf(pages: list[list[tuple]]) -> bytes:
    """A minimal PDF. Each page lists (x, y, text) or ("rect", x, y, w, h), in drawing order."""
    objects = ["<</Type/Catalog/Pages 2 0 R>>", "", "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"]
    kids = []
    for page in pages:
        body = "".join(
            "{1} {2} {3} {4} re f\n".format(*item) if item[0] == "rect"
            else "BT /F1 9 Tf {} {} Td ({}) Tj ET\n".format(*item)
            for item in page
        )
        objects.append(f"<</Length {len(body)}>>stream\n{body}\nendstream")
        objects.append(
            "<</Type/Page/Parent 2 0 R/MediaBox[0 0 576 780]/Resources<</Font<</F1 3 0 R>>>>"
            f"/Contents {len(objects)} 0 R>>"
        )
        kids.append(f"{len(objects)} 0 R")
    objects[1] = f"<</Type/Pages/Kids[{' '.join(kids)}]/Count {len(kids)}>>"
    out, offsets = "%PDF-1.4\n", []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj{obj}endobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{o:010} 00000 n \n" for o in offsets)
    out += f"trailer<</Size {len(objects) + 1}/Root 1 0 R>>\nstartxref\n{xref}\n%%EOF"
    return out.encode("latin-1")


def lines_of(text: str, x: int = 60, top: int = 700, words: int = 8):
    parts = text.split()
    chunks = [" ".join(parts[i : i + words]) for i in range(0, len(parts), words)]
    return [(x, top - 12 * i, chunk) for i, chunk in enumerate(chunks)]


@pytest.fixture
def notes_pdf() -> bytes:
    return make_pdf([[(60, 730, title), *lines_of(body)] for title, body in PAGES.items()])


class HashEmbedder(Embeddings):
    """Bag-of-words vectors: deterministic, and needs no model download."""

    def embed_query(self, text):
        vector = np.zeros(256)
        for word in re.findall(r"[a-z]+", text.lower()):
            vector[zlib.crc32(word.encode()) % 256] += 1
        return (vector / (np.linalg.norm(vector) or 1)).tolist()

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


@pytest.fixture
def embedder():
    return HashEmbedder()


@pytest.fixture
def library(notes_pdf, embedder):
    return Library().add(notes_pdf, "notes.pdf", embedder)[0]


def draft(**changes) -> DraftQuestion:
    return DraftQuestion(**{
        "type": "mcq", "working": "", "question": "What is solid carbon dioxide called?",
        "options": ["Dry ice", "Wet ice", "Steam", "Frost"], "answer": "Dry ice",
        "explanation": "It is known as dry ice.", "source_id": "S1",
        "quote": "Solid carbon dioxide is known as dry ice.", **changes,
    })


class ScriptedLLM:
    """Stands in for Gemini. Each schema maps to a list of replies; the last one repeats."""

    def __init__(self, drafts, solutions, grades=("S1",), taught=True):
        self.replies = {
            SearchQueries: [SearchQueries(queries=["dry ice"])],
            PassageGrade: [PassageGrade(taught_about_topic="", topic_is_taught=taught, relevant_ids=list(grades))],
            DraftQuiz: [DraftQuiz(questions=d) for d in drafts],
            Solutions: [Solutions(solutions=[
                Solution(number=i, working="", answer=a, answerable=ok, single_answer=True)
                for i, (a, ok) in enumerate(s, 1)
            ]) for s in solutions],
        }
        self.calls = []

    def with_diagrams(self, drafts, solutions):
        self.replies[DraftDiagramQuiz] = [DraftDiagramQuiz(questions=d) for d in drafts]
        self.replies[DiagramSolutions] = [DiagramSolutions(solutions=[
            DiagramSolution(number=i, working="", answer=a, answerable=True, single_answer=True,
                            needs_diagram=needs)
            for i, (a, needs) in enumerate(s, 1)
        ]) for s in solutions]
        return self

    def structured(self, schema, light=False):
        def reply(prompt):
            text = prompt if isinstance(prompt, list) else prompt.to_string()
            self.calls.append((schema.__name__, text))
            queue = self.replies[schema]
            return queue.pop(0) if len(queue) > 1 else queue[0]

        return RunnableLambda(reply)


def diagram_draft(**changes) -> DraftDiagramQuestion:
    return DraftDiagramQuestion(**{
        "figure_id": "F1", "question": "What does the arrow in the diagram show?", "working": "",
        "options": ["Heat", "Light", "Sound", "Mass"], "answer": "Heat",
        "explanation": "The arrow points from the flame.", **changes,
    })


def figure_page(caption="Fig. 1.1: Heating a beaker", paragraph="", box=(100, 450, 120, 100)):
    """A page with body text, a drawn rectangle below it, and a caption under that."""
    text = paragraph or (
        "Heat makes the particles of a solid move faster, as shown in Fig. 1.1, until it melts. " * 3
    )
    x, y, w, h = box
    return [*lines_of(text, words=14), (x, y - 20, caption), ("rect", x, y, w, h)]


@pytest.fixture
def figure_library(embedder):
    return Library().add(make_pdf([figure_page()]), "heat.pdf", embedder)[0]
