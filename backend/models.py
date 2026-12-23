from typing import Literal

from pydantic import BaseModel, Field

from backend.config import MAX_QUESTIONS

TextType = Literal["mcq", "true_false", "fill_blank"]
QuestionType = Literal[TextType, "diagram"]
Difficulty = Literal["easy", "medium", "hard"]


class QuizRequest(BaseModel):
    topic: str = Field(min_length=2, max_length=300)
    num_questions: int = Field(default=5, ge=1, le=MAX_QUESTIONS)
    difficulty: Difficulty = "medium"
    question_types: list[QuestionType] = Field(default=["mcq"], min_length=1)
    doc_ids: list[str] | None = None


class Source(BaseModel):
    document: str
    chapter: str = ""
    section: str = ""
    page: int
    quote: str


class Question(BaseModel):
    type: QuestionType
    question: str
    options: list[str]
    answer: str
    explanation: str
    source: Source
    figure_id: str | None = Field(default=None, description="Image at /figures/{figure_id}")


class QuizResponse(BaseModel):
    topic: str
    questions: list[Question]
    message: str = ""
    trace: list[str] = []


# --- What the LLM fills in -------------------------------------------------
# Fields are written in order, so `working` comes before the answer it leads to.


class SearchQueries(BaseModel):
    queries: list[str] = Field(description="Three short, different search queries")


class PassageGrade(BaseModel):
    taught_about_topic: str = Field(
        description="What the passages teach about the topic itself, in one or two sentences"
    )
    topic_is_taught: bool = Field(
        description="True if they define, describe or explain the topic itself; false if they only "
                    "mention it, or only teach something related"
    )
    relevant_ids: list[str] = Field(description="IDs of passages that teach the topic, e.g. S2")


class DraftQuestion(BaseModel):
    type: TextType
    question: str
    working: str = Field(description="Work the answer out step by step before giving it")
    options: list[str] = Field(description="4 for mcq; True, False for true_false; empty otherwise")
    answer: str = Field(description="For mcq and true_false, an exact copy of the right option")
    explanation: str = Field(description="One or two sentences on why the answer is right")
    source_id: str = Field(description="ID of the passage used, e.g. S2")
    quote: str = Field(description="Sentence copied word for word from that passage as proof")


class DraftQuiz(BaseModel):
    questions: list[DraftQuestion]


class Solution(BaseModel):
    number: int
    working: str = Field(description="Work the answer out step by step before giving it")
    answer: str = Field(description="Your answer, using only the passage")
    answerable: bool = Field(description="False if the passage does not settle the question")
    single_answer: bool = Field(description="False if more than one option could be right")


class Solutions(BaseModel):
    solutions: list[Solution]


class DraftDiagramQuestion(BaseModel):
    figure_id: str = Field(description="ID of the diagram, e.g. F2")
    question: str
    working: str = Field(description="Work the answer out step by step before giving it")
    options: list[str] = Field(description="Exactly 4")
    answer: str = Field(description="An exact copy of the right option")
    explanation: str = Field(description="One or two sentences on why the answer is right")


class DraftDiagramQuiz(BaseModel):
    questions: list[DraftDiagramQuestion]


class DiagramSolution(Solution):
    needs_diagram: bool = Field(
        description="False if a student could answer without looking at the diagram"
    )


class DiagramSolutions(BaseModel):
    solutions: list[DiagramSolution]
