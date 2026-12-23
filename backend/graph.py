"""Corrective, self-checking RAG as a LangGraph state machine.

route -> chapter ---------------------------------> generate -> verify -> done
      -> expand -> retrieve -> grade --(relevant)-----^  ^---------|  (too few survived)
           ^--------------------|  (nothing relevant: rewrite once, then decline)

When diagram questions are wanted, a diagram step (draft, then solve blind) runs before generate.
"""
import base64
import random
import re
from difflib import SequenceMatcher
from typing import TypedDict

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from backend import llm as prompts
from backend.figures import Figure
from backend.library import Library
from backend.models import (
    DiagramSolutions, DraftDiagramQuestion, DraftDiagramQuiz, DraftQuestion, DraftQuiz,
    PassageGrade, Question, QuizRequest, QuizResponse, SearchQueries, Solutions, Source,
)
from backend.retrieval import HybridSearch

MAX_SEARCHES = 2
MAX_DRAFTS = 3
# A writer that argues with itself in the explanation is not sure of the answer.
DOUBT = re.compile(r"\b(?:wait|hold on|let me|let us (?:re)?check|let's|re-?check|oops)\b", re.I)
# Material the student never sees.
HIDDEN = re.compile(
    r"\b(?:the|these|this) (?:notes|passages?|captions?|text(?:book)?)\b|\bfig(?:ure|\.)?\s*\d", re.I
)
DIAGRAM_BATCH = 5  # images per model call
CHAPTER = re.compile(r"\b(?:chapter|chap|ch|unit|lesson)\.?\s*(\d{1,2})\b", re.I)


class State(TypedDict, total=False):
    request: QuizRequest
    chapter: int | None
    topic: str
    queries: list[str]
    passages: list[Document]
    searches: int
    drafts: list[DraftQuestion]
    rounds: int
    questions: list[Question]
    message: str
    trace: list[str]


def normalize(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def same_answer(a: str, b: str) -> bool:
    a, b = normalize(a), normalize(b)
    return bool(a) and (a == b or SequenceMatcher(None, a, b).ratio() >= 0.85)


def quote_support(quote: str, passage: str) -> float:
    """Share of the quote's word trigrams that really occur in the passage."""
    words, body = normalize(quote).split(), f" {normalize(passage)} "
    if len(words) < 3:
        return 0.0
    grams = [" ".join(words[i : i + 3]) for i in range(len(words) - 2)]
    return sum(f" {gram} " in body for gram in grams) / len(grams)


def structural_problem(draft: DraftQuestion, passages: dict[str, Document]) -> str | None:
    """Checks that need no LLM. Returns why the draft is unusable, or None."""
    if draft.source_id not in passages:
        return "cites a passage that does not exist"
    if quote_support(draft.quote, passages[draft.source_id].page_content) < 0.7:
        return "quote is not in the source"
    if wording := _wording_problem(draft):
        return wording
    options = [o.strip().lower() for o in draft.options]
    if draft.type == "fill_blank":
        return None if "__" in draft.question and draft.answer.strip() else "malformed blank"
    if draft.type == "true_false" and sorted(options) != ["false", "true"]:
        return "malformed true/false"
    if draft.type == "mcq":
        return _choice_problem(draft.options, draft.answer)
    if draft.answer.strip().lower() not in options:
        return "answer is not one of the options"
    return None


def _wording_problem(draft: DraftQuestion | DraftDiagramQuestion) -> str | None:
    if HIDDEN.search(draft.question):
        return "refers to something the student cannot see"
    return "explanation is unsure of itself" if DOUBT.search(draft.explanation) else None


def _choice_problem(options: list[str], answer: str) -> str | None:
    options = [o.strip().lower() for o in options]
    if len(options) != 4 or len(set(options)) != 4:
        return "needs four distinct options"
    return None if answer.strip().lower() in options else "answer is not one of the options"


def _picture(figure: Figure) -> dict:
    data = base64.b64encode(figure.image).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


def _label(passages: list[Document]) -> dict[str, Document]:
    return {f"S{i}": p for i, p in enumerate(passages, start=1)}


def _render(passages: list[Document]) -> str:
    return "\n\n".join(
        f'<passage id="{key}" section="{p.metadata["section"]}">\n{p.page_content}\n</passage>'
        for key, p in _label(passages).items()
    )


def _spread(items: list, count: int) -> list:
    if len(items) <= count:
        return items
    return [items[int(i * len(items) / count)] for i in range(count)]


class QuizPipeline:
    def __init__(self, library: Library, embedder, reranker, llm):
        self.library, self.embedder, self.reranker, self.llm = library, embedder, reranker, llm
        self.graph = self._build()

    def _ask(self, prompt, schema, **values):
        light = schema is not DraftQuiz  # only the writing step needs the stronger model
        return (prompt | self.llm.structured(schema, light=light)).invoke(values)

    def _build(self):
        graph = StateGraph(State)
        for name in ("route", "chapter", "expand", "retrieve", "grade", "diagram", "generate", "verify"):
            graph.add_node(f"{name}_step", getattr(self, f"_{name}"))
        graph.add_edge(START, "route_step")
        graph.add_conditional_edges("route_step", self._after_route,
                                    ["chapter_step", "expand_step", END])
        graph.add_edge("chapter_step", "diagram_step")
        graph.add_edge("expand_step", "retrieve_step")
        graph.add_edge("retrieve_step", "grade_step")
        graph.add_conditional_edges("grade_step", self._after_grade,
                                    ["diagram_step", "expand_step", END])
        graph.add_conditional_edges("diagram_step", self._after_diagram, ["generate_step", END])
        graph.add_edge("generate_step", "verify_step")
        graph.add_conditional_edges("verify_step", self._after_verify, ["generate_step", END])
        return graph.compile()

    def run(self, request: QuizRequest) -> QuizResponse:
        state = self.graph.invoke(
            {"request": request, "trace": [], "questions": [], "searches": 0, "rounds": 0}
        )
        questions = state["questions"][: request.num_questions]
        message = state.get("message", "")
        if not message and len(questions) < request.num_questions:
            message = (
                f"Only {len(questions)} of {request.num_questions} questions passed the checks. "
                "Try a broader topic."
            )
        return QuizResponse(
            topic=request.topic, questions=questions, message=message, trace=state["trace"]
        )

    # --- Routing: "chapter 9" is a metadata filter, not a semantic query ---

    def _route(self, state: State) -> State:
        request = state["request"]
        topic = request.topic.strip()
        scope = self.library.select(request.doc_ids)
        if not scope.children:
            return {"topic": "", "message": "Add a PDF first: there is nothing to search yet."}

        known = {n: title for d in scope.documents for n, title in d.chapters.items()}
        chapter, rest = None, topic
        if known and (match := CHAPTER.search(topic)):
            chapter = int(match[1])
            if chapter not in known:
                return {"topic": "", "message": f"There is no chapter {chapter} in this book."}
            rest = re.sub(r"^[\s:,.–-]+|[\s:,.–-]+$", "", CHAPTER.sub("", topic))
        for number, title in known.items():
            if normalize(rest) == normalize(title) and chapter in (None, number):
                chapter, rest = number, ""
        note = f"Scope: chapter {chapter}, {known[chapter]}" if chapter else "Scope: whole library"
        return {"chapter": chapter, "topic": rest, "trace": [note]}

    @staticmethod
    def _after_route(state: State) -> str:
        if state.get("message"):
            return END
        return "expand_step" if state["topic"] else "chapter_step"

    def _chapter(self, state: State) -> State:
        """A whole chapter: sample it evenly so the quiz covers all of it."""
        request = state["request"]
        scope = self.library.select(request.doc_ids, state["chapter"])
        parents = [p for p in scope.parents.values() if len(p.page_content) > 300]
        parents = parents or list(scope.parents.values())
        passages = _spread(parents, max(8, request.num_questions + 3))
        return {
            "topic": passages[0].metadata["chapter_title"], "passages": passages,
            "trace": state["trace"] + [f"Sampled {len(passages)} passages across the chapter"],
        }

    # --- Corrective retrieval ---

    def _expand(self, state: State) -> State:
        hint = ""
        if state["searches"]:
            hint = (
                "These queries found nothing relevant, so try synonyms or the broader concept: "
                + "; ".join(state["queries"])
            )
        found = self._ask(prompts.EXPAND, SearchQueries, topic=state["topic"], hint=hint)
        queries = [state["topic"], *(q for q in found.queries[:4] if q.strip())]
        return {"queries": queries, "trace": state["trace"] + ["Searched: " + " | ".join(queries)]}

    def _retrieve(self, state: State) -> State:
        request = state["request"]
        scope = self.library.select(request.doc_ids, state["chapter"])
        search = HybridSearch(scope, self.embedder, self.reranker)
        passages = search.search(state["queries"], k=max(6, min(10, request.num_questions + 2)))
        return {"passages": passages, "searches": state["searches"] + 1}

    def _grade(self, state: State) -> State:
        labelled = _label(state["passages"])
        grade = self._ask(
            prompts.GRADE, PassageGrade, topic=state["topic"], passages=_render(state["passages"])
        )
        chosen = set(grade.relevant_ids) if grade.topic_is_taught else set()
        kept = [p for key, p in labelled.items() if key in chosen]
        update: State = {
            "passages": kept,
            "trace": state["trace"] + [f"Kept {len(kept)} of {len(labelled)} passages as relevant"],
        }
        if not kept and state["searches"] >= MAX_SEARCHES:
            update["message"] = (
                f"Your documents do not seem to cover “{state['request'].topic}”, so no quiz was "
                "written. Try another topic or add a PDF that covers it."
            )
        return update

    @staticmethod
    def _after_grade(state: State) -> str:
        if state.get("message"):
            return END
        return "diagram_step" if state["passages"] else "expand_step"

    # --- Diagram questions ---

    def _find_figures(self, state: State) -> list[Figure]:
        request = state["request"]
        figures = self.library.select(request.doc_ids, state["chapter"]).figures.values()
        if not state["topic"] or not state.get("queries"):  # a whole chapter
            figures = list(figures)
            random.shuffle(figures)
            return figures
        order = {p.metadata["parent_id"]: i for i, p in enumerate(state["passages"])}
        ranked = [
            (min(order[p] for p in figure.parent_ids if p in order), figure)
            for figure in figures if any(p in order for p in figure.parent_ids)
        ]
        return [figure for _, figure in sorted(ranked, key=lambda pair: pair[0])]

    def _diagram(self, state: State) -> State:
        request = state["request"]
        if "diagram" not in request.question_types:
            return {}
        # An equal share for each requested type; text questions fill any gap.
        share = -(-request.num_questions // len(request.question_types))
        figures = self._find_figures(state)
        if not figures:
            update: State = {"trace": state["trace"] + ["Found no diagrams for this topic"]}
            if request.question_types == ["diagram"]:
                update["message"] = (
                    f"There are no diagrams about “{request.topic}” in your documents. "
                    "Try a whole chapter or another question type."
                )
            return update

        accepted: list[Question] = []
        drafted = 0
        batches = [
            figures[i : i + DIAGRAM_BATCH] for i in range(0, len(figures), DIAGRAM_BATCH)
        ]
        # With few diagrams, go round again and ask something different about them.
        for turn in range(MAX_DRAFTS):
            if len(accepted) >= share:
                break
            batch = batches[turn % len(batches)]
            drafts = self._draft_diagrams(request, batch, share - len(accepted), accepted)
            drafted += len(drafts)
            accepted += self._solve_diagrams(batch, drafts)
        return {
            "questions": accepted[:share],
            "trace": state["trace"] + [
                f"Found {len(figures)} diagrams; drafted {drafted} questions, "
                f"{len(accepted)} passed the checks"
            ],
        }

    def _notes(self, figure: Figure) -> str:
        return self.library.parents[figure.parent_ids[0]].page_content

    def _draft_diagrams(
        self, request: QuizRequest, figures: list[Figure], missing: int, accepted: list[Question]
    ) -> list[tuple[Figure, DraftDiagramQuestion]]:
        content: list = []
        labelled = {f"F{i}": figure for i, figure in enumerate(figures, start=1)}
        for key, figure in labelled.items():
            content += [
                {"type": "text", "text": f"Diagram {key}. Caption: {figure.caption or 'none'}\n"
                                         f"<notes>\n{self._notes(figure)}\n</notes>"},
                _picture(figure),
            ]
        avoid = "".join(f"\n- {q.question}" for q in accepted)
        content.append({"type": "text", "text": (
            f"Topic: {request.topic}\nDifficulty: {request.difficulty}\n"
            f"Write {missing + 1} questions, using as many different diagrams as you can."
            + (f"\nDo not repeat these questions:{avoid}" if avoid else "")
        )})
        quiz = self.llm.structured(DraftDiagramQuiz).invoke(
            [SystemMessage(prompts.DIAGRAM_GENERATE), HumanMessage(content)]
        )
        seen = [normalize(q.question) for q in accepted]
        return [
            (labelled[d.figure_id], d) for d in quiz.questions
            if d.figure_id in labelled and not _choice_problem(d.options, d.answer)
            and not _wording_problem(d)
            and normalize(d.question) not in seen
        ]

    def _solve_diagrams(
        self, figures: list[Figure], drafts: list[tuple[Figure, DraftDiagramQuestion]]
    ) -> list[Question]:
        if not drafts:
            return []
        content: list = []
        ordered = sorted(drafts, key=lambda pair: figures.index(pair[0]))
        shown = None
        for i, (figure, draft) in enumerate(ordered, start=1):
            if figure is not shown:
                content += [_picture(figure), {
                    "type": "text", "text": f"<notes>\n{self._notes(figure)}\n</notes>",
                }]
                shown = figure
            content.append({"type": "text", "text": (
                f"Question {i} (about the diagram above): {draft.question}\n"
                f"Options: {' | '.join(draft.options)}"
            )})
        solved = self.llm.structured(DiagramSolutions, light=True).invoke(
            [SystemMessage(prompts.DIAGRAM_SOLVE), HumanMessage(content)]
        )
        solutions = {s.number: s for s in solved.solutions}
        kept = []
        for i, (figure, draft) in enumerate(ordered, start=1):
            solution = solutions.get(i)
            if (
                solution and solution.answerable and solution.single_answer
                and solution.needs_diagram
                and solution.answer.strip().lower() == draft.answer.strip().lower()
            ):
                kept.append(self._finish_diagram(figure, draft))
        return kept

    def _finish_diagram(self, figure: Figure, draft: DraftDiagramQuestion) -> Question:
        options = [o.strip() for o in draft.options]
        answer = next(o for o in options if o.lower() == draft.answer.strip().lower())
        random.shuffle(options)
        meta = self.library.parents[figure.parent_ids[0]].metadata
        return Question(
            type="diagram", question=draft.question.strip(), options=options, answer=answer,
            explanation=draft.explanation.strip(), figure_id=figure.figure_id,
            source=Source(
                document=meta["source"], chapter=meta["chapter_title"], section=meta["section"],
                page=figure.page,
                quote=f"Fig. {figure.label}" + (f": {figure.caption}" if figure.caption else ""),
            ),
        )

    @staticmethod
    def _after_diagram(state: State) -> str:
        request = state["request"]
        done = len(state["questions"]) >= request.num_questions
        return END if done or request.question_types == ["diagram"] else "generate_step"

    # --- Generation with verification ---

    def _generate(self, state: State) -> State:
        request = state["request"]
        missing = request.num_questions - len(state["questions"])
        avoid = "\n".join(f"- {q.question}" for q in state["questions"])
        quiz = self._ask(
            prompts.GENERATE, DraftQuiz,
            topic=state["topic"], difficulty=request.difficulty,
            count=missing + (missing + 3) // 4,  # spares, since some will be rejected
            types=", ".join(t for t in request.question_types if t != "diagram"),
            avoid=f"Do not repeat these questions:\n{avoid}" if avoid else "",
            passages=_render(state["passages"]),
        )
        return {"drafts": quiz.questions, "rounds": state["rounds"] + 1}

    def _verify(self, state: State) -> State:
        """Keep a question only if a solver who cannot see the key reaches the same answer."""
        request, passages = state["request"], _label(state["passages"])
        seen = [normalize(q.question) for q in state["questions"]]
        candidates: list[DraftQuestion] = []
        for draft in state["drafts"]:
            text = normalize(draft.question)
            if draft.type not in request.question_types or structural_problem(draft, passages):
                continue
            if any(SequenceMatcher(None, text, other).ratio() > 0.9 for other in seen):
                continue
            seen.append(text)
            candidates.append(draft)

        accepted = list(state["questions"])
        if candidates:
            exam = "\n\n".join(
                f"Question {i}: {d.question}\n"
                + (f"Options: {' | '.join(d.options)}\n" if d.options else "")
                + f"<passage>\n{passages[d.source_id].page_content}\n</passage>"
                for i, d in enumerate(candidates, start=1)
            )
            solved = self._ask(prompts.SOLVE, Solutions, questions=exam)
            solutions = {s.number: s for s in solved.solutions}
            for i, draft in enumerate(candidates, start=1):
                solution = solutions.get(i)
                if (
                    solution and solution.answerable and solution.single_answer
                    and same_choice(draft, solution.answer)
                ):
                    accepted.append(_finish(draft, passages[draft.source_id]))
        kept = len(accepted) - len(state["questions"])
        return {
            "questions": accepted,
            "trace": state["trace"]
            + [f"Drafted {len(state['drafts'])} questions, {kept} passed the checks"],
        }

    @staticmethod
    def _after_verify(state: State) -> str:
        enough = len(state["questions"]) >= state["request"].num_questions
        return END if enough or state["rounds"] >= MAX_DRAFTS else "generate_step"


def same_choice(draft: DraftQuestion, answer: str) -> bool:
    """Options can differ by one character (20 m, 200 m), so only free text is matched loosely."""
    if draft.type == "fill_blank":
        return same_answer(draft.answer, answer)
    return draft.answer.strip().lower() == answer.strip().lower()


def quote_page(quote: str, passage: Document) -> int:
    """The page a quote is on; a passage can run over a page break."""
    page = passage.metadata["page"]
    body = passage.page_content.lower()
    words = quote.lower().split()
    position = next(
        (at for i in range(max(1, len(words) - 3))
         if (at := body.find(" ".join(words[i : i + 4]))) >= 0), 0,
    )
    for number, offset in passage.metadata.get("page_breaks", []):
        if position >= offset:
            page = number
    return page


def _finish(draft: DraftQuestion, passage: Document) -> Question:
    options, answer = [o.strip() for o in draft.options], draft.answer.strip()
    if draft.type == "mcq":
        answer = next(o for o in options if o.lower() == answer.lower())
        random.shuffle(options)  # models favour some positions for the right answer
    elif draft.type == "true_false":
        options, answer = ["True", "False"], answer.capitalize()
    else:
        options = []
    meta = passage.metadata
    return Question(
        type=draft.type, question=draft.question.strip(), options=options, answer=answer,
        explanation=draft.explanation.strip(),
        source=Source(
            document=meta["source"], chapter=meta["chapter_title"], section=meta["section"],
            page=quote_page(draft.quote, passage), quote=draft.quote.strip(),
        ),
    )
