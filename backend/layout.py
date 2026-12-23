"""Where the text sits on a PDF page: line boxes and the gutter between columns."""
from collections import Counter
from dataclasses import dataclass


@dataclass
class Line:
    text: str
    left: float
    bottom: float
    right: float
    top: float

    @property
    def middle(self) -> float:
        return (self.top + self.bottom) / 2

    @property
    def width(self) -> float:
        return self.right - self.left


@dataclass
class Layout:
    plain: list[str]  # text in drawing order, always available
    lines: list[Line]
    gutter: float
    two_columns: bool = False

    def side(self, line: Line) -> str:
        """L or R for a column, F for a line that crosses the gutter."""
        if line.right <= self.gutter:
            return "L"
        return "R" if line.left >= self.gutter else "F"


def read_layout(page) -> Layout:
    textpage = page.get_textpage()
    count = textpage.count_chars()
    text = textpage.get_text_range() if count else ""
    plain = [line.strip() for line in text.splitlines() if line.strip()]
    width = page.get_width()
    if len(text) != count:  # indices would not line up with character boxes
        return Layout(plain, [], width / 2)

    lines, start = [], 0
    for raw in text.splitlines(keepends=True):
        boxes = [
            textpage.get_charbox(start + i) for i, ch in enumerate(raw) if not ch.isspace()
        ]
        start += len(raw)
        if boxes:
            left, bottom, right, top = zip(*boxes)
            lines.append(Line(raw.strip(), min(left), min(bottom), max(right), max(top)))

    # The gutter is the x that the fewest lines cross. It is not always the page
    # centre: books mirror their margins on odd and even pages.
    candidates = [width * n / 200 for n in range(80, 121)]
    crossings = [sum(line.left < x < line.right for line in lines) for x in candidates]
    best = [x for x, n in zip(candidates, crossings) if n == min(crossings)]
    layout = Layout(plain, lines, best[len(best) // 2])
    sides = Counter(map(layout.side, lines))
    layout.two_columns = (
        min(sides["L"], sides["R"]) >= 5 and sides["F"] <= 0.25 * len(lines)
    )
    return layout
