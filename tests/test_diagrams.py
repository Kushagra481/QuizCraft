import io

import pytest
from PIL import Image

from backend.graph import QuizPipeline
from backend.ingest import parse_pdf
from backend.library import Library
from backend.models import QuizRequest
from tests.conftest import ScriptedLLM, diagram_draft, draft, figure_page, make_pdf


def run(library, embedder, llm, **request):
    request = {"topic": "heat", "num_questions": 1, "question_types": ["diagram"], **request}
    return QuizPipeline(library, embedder, None, llm).run(QuizRequest(**request))


def scripted(drafts, solutions):
    return ScriptedLLM([[draft()]], [[("Dry ice", True)]]).with_diagrams(drafts, solutions)


def test_figure_is_cropped_without_text_or_caption(figure_library):
    figure = next(iter(figure_library.figures.values()))
    assert (figure.label, figure.caption, figure.page) == ("1.1", "Heating a beaker", 1)
    image = Image.open(io.BytesIO(figure.image))
    # The 120 x 100 pt box at 2x, plus its padding. Any text would make it larger.
    assert abs(image.width - 256) < 6 and abs(image.height - 216) < 6


def test_mentions_in_a_sentence_are_not_captions():
    page = figure_page(caption="Fig. 1.1 shows a beaker being heated")
    assert parse_pdf(make_pdf([page]), "x.pdf").figures == []


def test_figures_survive_saving_and_old_images_are_removed(figure_library, tmp_path):
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "old.jpg").write_bytes(b"x")
    figure_library.save(tmp_path)
    assert Library.load(tmp_path).figures == figure_library.figures
    assert not (tmp_path / "figures" / "old.jpg").exists()


def test_diagram_question_carries_its_image(figure_library, embedder):
    llm = scripted([[diagram_draft()]], [[("Heat", True)]])
    question = run(figure_library, embedder, llm).questions[0]
    assert question.type == "diagram" and question.figure_id in figure_library.figures
    assert question.source.quote == "Fig. 1.1: Heating a beaker"


def test_solver_sees_the_image_but_not_the_key(figure_library, embedder):
    llm = scripted([[diagram_draft(explanation="SECRET")]], [[("Heat", True)]])
    run(figure_library, embedder, llm)
    messages = str(next(text for name, text in llm.calls if name == "DiagramSolutions"))
    assert "data:image/jpeg;base64," in messages
    assert "SECRET" not in messages


@pytest.mark.parametrize("drafted, solved", [
    (diagram_draft(), ("Light", True)),  # solver disagrees
    (diagram_draft(), ("Heat", False)),  # answerable without the picture
    (diagram_draft(figure_id="F9"), ("Heat", True)),
    (diagram_draft(question="Which part is described in the notes?"), ("Heat", True)),
    (diagram_draft(explanation="It is heat. Wait, let us check."), ("Heat", True)),
])
def test_bad_diagram_questions_are_dropped(figure_library, embedder, drafted, solved):
    quiz = run(figure_library, embedder, scripted([[drafted]], [[solved]]))
    assert quiz.questions == [] and quiz.message


def test_mixed_quiz_fills_up_with_text_questions(library, embedder):
    llm = scripted([[]], [[]])  # this library has no figures
    quiz = run(library, embedder, llm, topic="dry ice", question_types=["mcq", "diagram"])
    assert [q.type for q in quiz.questions] == ["mcq"]


def test_no_diagrams_is_explained(library, embedder):
    assert "no diagrams" in run(library, embedder, scripted([[]], [[]])).message
