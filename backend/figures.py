"""Find captioned figures on PDF pages and crop them.

Textbook drawings are often thousands of vector strokes, not one embedded image. So each figure is
located by its caption: it fills the space above, up to the nearest body text.
"""
import io
import re
from dataclasses import dataclass, field

from PIL import Image, ImageChops

from backend.layout import Layout, Line, read_layout

# "Fig. 5.5: Animal cell" or a bare "Fig. 8.4". Not "Fig. 7.7 shows..." inside a sentence.
CAPTION = re.compile(r"^Fig(?:ure|\.)?\s*(\d+(?:\.\d+)?)\s*(?::|$|(?=Fig))", re.I)
SCALE = 2.0
MAX_SIDE = 900
GUTTER_INSET = 6  # keeps the printed rule between columns out of the crop
MIN_POINTS = 45  # smaller crops are stray marks, not figures


@dataclass
class Figure:
    figure_id: str
    doc_id: str
    label: str
    caption: str
    chapter: int | None
    page: int
    parent_ids: list[str] = field(default_factory=list)
    image: bytes = b""


def _caption_text(lines: list[Line], start: int) -> tuple[str, float]:
    """The whole caption, which may run over several lines, and its lowest point."""
    text, last = lines[start].text, lines[start]
    for line in lines[start + 1 : start + 4]:
        gap = last.bottom - line.top
        if text.endswith(".") or not -3 < gap < 6 or abs(line.middle - last.middle) < 3:
            break
        if line.right < last.left or line.left > last.right:
            break
        text, last = f"{text} {line.text}", line
    label = CAPTION.match(text)[1]
    # Bold captions are drawn several times over: "Fig. 2.4: Fig. 2.4: The Tyndall effect".
    text = re.sub(rf"(?:Fig(?:ure|\.)?\s*{re.escape(label)}\s*:?\s*)+", "", text, count=1)
    return re.sub(r"[\x02\ufffe]\s*", "", text).strip(), last.bottom


def _region(layout: Layout, caption: Line, page_box) -> tuple[float, float, float, float]:
    left, _, right, top = page_box
    side = layout.side(caption) if layout.two_columns else "F"
    if side == "L":
        right = layout.gutter - GUTTER_INSET
    elif side == "R":
        left = layout.gutter + GUTTER_INSET
    column = [
        line for line in layout.lines
        if line.bottom >= caption.top - 1 and line.right > left and line.left < right
        and line is not caption
    ]
    widest = max((min(line.right, right) - max(line.left, left) for line in column), default=0)
    # Labels inside a drawing are short; body text fills most of the column.
    text_width = (right - left) * (0.6 if side != "F" else 0.33)
    body = [
        line for line in column
        if line.width >= min(text_width, max(widest * 0.8, 100)) and len(line.text.split()) > 3
    ]
    ceiling = min((line.bottom for line in body), default=top - 45)  # skips the running head
    # The last line of a paragraph can be short: step past lines set tight below it.
    for line in sorted(column, key=lambda item: -item.top):
        if line.top <= ceiling + 1 and ceiling - line.top < 5 and len(line.text) > 3:
            ceiling = min(ceiling, line.bottom)
    return left, caption.top + 1, right, ceiling - 1


def _trim(image: Image.Image) -> Image.Image | None:
    """Cut the white margin off."""
    difference = ImageChops.difference(image, Image.new("RGB", image.size, "white"))
    box = difference.convert("L").point(lambda v: 255 if v > 24 else 0).getbbox()
    if not box or min(box[2] - box[0], box[3] - box[1]) < MIN_POINTS * SCALE:
        return None
    pad = 8
    return image.crop((
        max(0, box[0] - pad), max(0, box[1] - pad),
        min(image.width, box[2] + pad), min(image.height, box[3] + pad),
    ))


def page_figures(page) -> list[tuple[str, str, bytes]]:
    """(number, caption, JPEG) for every captioned figure on the page."""
    layout = read_layout(page)
    captions = [
        (i, line) for i, line in enumerate(layout.lines) if CAPTION.match(line.text)
    ]
    if not captions:
        return []
    box = page.get_bbox()
    rendered = page.render(scale=SCALE).to_pil().convert("RGB")
    found = []
    for i, line in captions:
        left, bottom, right, top = _region(layout, line, box)
        for _, other in captions:  # a figure stops at the caption of the one above it
            if other is not line and line.top < other.bottom < top and (
                other.right > left and other.left < right
            ):
                top = other.bottom - 1
        if top - bottom < MIN_POINTS:
            continue
        crop = _trim(rendered.crop((
            int((left - box[0]) * SCALE), int((box[3] - top) * SCALE),
            int((right - box[0]) * SCALE), int((box[3] - bottom) * SCALE),
        )))
        if crop is None:
            continue
        crop.thumbnail((MAX_SIDE, MAX_SIDE))
        buffer = io.BytesIO()
        crop.save(buffer, "JPEG", quality=80, optimize=True)
        found.append((CAPTION.match(line.text)[1], _caption_text(layout.lines, i)[0], buffer.getvalue()))
    return found
