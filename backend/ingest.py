"""PDF -> clean, section-aware parent and child chunks."""
import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field

import pypdfium2 as pdfium
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend import config
from backend.figures import Figure, page_figures
from backend.layout import read_layout

TOC_LINE = re.compile(r"^Chapter\s+(\d{1,2})\s+(.+?)\s+(\d{1,4})$", re.I)
TOC_END = re.compile(r"^(?:answers|appendix|index|glossary)\b.*?(\d{1,4})", re.I)
HEADING = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){1,2})\s+([A-Z].*)$")
RUNNING_HEAD = re.compile(r"^(?:(\d{1,4})\s+[A-Z][A-Z ]+|[A-Z][A-Z ,?'’&-]+\s+(\d{1,4}))$")
EXERCISES = {"exercise", "exercises"}
SEPARATORS = ["\n\n", ". ", "? ", "\n", " ", ""]


class IngestError(ValueError):
    """The PDF cannot be used; the message is safe to show to the user."""


@dataclass
class ParsedDocument:
    doc_id: str
    name: str
    pages: int
    chapters: dict[int, str]
    parents: list[Document] = field(default_factory=list)
    children: list[Document] = field(default_factory=list)
    figures: list[Figure] = field(default_factory=list)


def _page_lines(page) -> list[str]:
    """Lines of a page in reading order.

    PDF content streams store text in drawing order. In two-column textbooks the
    right column is often drawn first, so lines are regrouped by position.
    """
    layout = read_layout(page)
    if not layout.two_columns:
        heading = next((n for n in layout.lines if n.text.lower() in EXERCISES), None)
        if heading is None:
            return layout.plain
        # This heading decides what is indexed, so put it where it is printed.
        others = [line for line in layout.lines if line is not heading]
        above = [line.text for line in others if line.middle > heading.middle]
        return above + [heading.text] + [n.text for n in others if n.middle <= heading.middle]

    # Full-width lines cut the page into bands; read each band left, then right.
    cuts = [line.middle for line in layout.lines if layout.side(line) == "F"]

    def key(line):
        band = sum(1 for cut in cuts if cut > line.middle)
        return band, {"L": 0, "R": 1, "F": 2}[layout.side(line)]

    return [line.text for line in sorted(layout.lines, key=key)]


def _clean(line: str) -> str:
    line = re.sub(r"[\ue000-\uf8ff]", " ", line)  # private-use glyphs from equations
    line = re.sub(r"(?:Activity[\s_]*)+(?=\d)", "Activity ", line)
    return re.sub(r"\s+", " ", line).strip()


def _dehyphenate(lines: list[str]) -> str:
    text = "\n".join(lines)
    return re.sub(r"[\x02\ufffe]\n?", "", text)


def _find_chapters(pages: list[list[str]]) -> tuple[dict[int, tuple[str, int]], int | None]:
    """Read the contents page: {number: (title, first printed page)}, end page."""
    for lines in pages[:40]:
        found = [m for m in map(TOC_LINE.match, lines) if m]
        if len(found) >= 3:
            chapters = {int(m[1]): (m[2].strip().title(), int(m[3])) for m in found}
            end = next((int(m[1]) for m in map(TOC_END.match, lines) if m), None)
            return chapters, end
    return {}, None


def _page_offset(pages: list[list[str]]) -> int | None:
    """PDF index minus printed page number, taken from the running heads."""
    votes: Counter[int] = Counter()
    for index, lines in enumerate(pages):
        for line in lines[:2] + lines[-2:]:
            if m := RUNNING_HEAD.match(line):
                votes[index - int(m[1] or m[2])] += 1
    if not votes:
        return None
    offset, count = votes.most_common(1)[0]
    return offset if count >= 3 else None


def _printed_pages(pages: list[list[str]], offset: int | None) -> list[int]:
    """Printed number of every page. PDFs can repeat or drop a page, so the offset may drift."""
    if offset is None:
        return [index + 1 for index in range(len(pages))]
    printed = []
    for index, lines in enumerate(pages):
        heads = (RUNNING_HEAD.match(line) for line in lines)
        numbers = [int(m[1] or m[2]) for m in heads if m]
        near = [n for n in numbers if abs(index - offset - n) <= 2]
        if near:
            offset = index - near[0]
        printed.append(index - offset)
    return printed


def _boilerplate(pages: list[list[str]]) -> set[str]:
    if len(pages) < 5:
        return set()
    seen = Counter(line for lines in pages for line in set(lines))
    return {line for line, n in seen.items() if n > len(pages) / 2 and len(line) > 3}


def _heading_continues(title: str, following: str) -> bool:
    if not following or following[-1] in ".,;:" or HEADING.match(following):
        return False
    if title.isupper():
        return following.isupper() and len(following) > 2 and "ACTIVITY" not in following
    return (
        len(title) > 18
        and title[-1] != "?"
        and len(following.split()) <= 4
        and following[0].isupper()
        and not following.startswith(("Activity", "Fig", "Table", "Q"))
    )


def parse_pdf(data: bytes, name: str) -> ParsedDocument:
    doc_id = hashlib.sha256(data).hexdigest()[:12]
    try:
        pdf = pdfium.PdfDocument(data)
    except pdfium.PdfiumError as exc:
        raise IngestError("This file is not a readable PDF (or it is password protected).") from exc
    try:
        pages = [
            [line for line in map(_clean, _dehyphenate(_page_lines(page)).splitlines()) if line]
            for page in pdf
        ]
        drawings = [page_figures(page) for page in pdf]
    finally:
        pdf.close()

    if sum(len(line) for lines in pages for line in lines) < 200:
        raise IngestError("No text found. This looks like a scanned PDF; run OCR on it first.")

    toc, end = _find_chapters(pages)
    offset = _page_offset(pages) if toc else None
    if offset is None:
        toc = {}
    noise = _boilerplate(pages)
    printed_pages = _printed_pages(pages, offset)

    # Walk line by line, opening a new section at each numbered heading.
    sections: list[dict] = []
    chapter = None
    for index, lines in enumerate(pages):
        printed = printed_pages[index]
        if toc:
            current = max((n for n, (_, first) in toc.items() if first <= printed), default=None)
            if current is None or (end and printed >= end):
                continue  # front matter, answer keys
            if current != chapter:
                chapter = current
                sections.append({"chapter": chapter, "title": "Introduction", "lines": []})
        elif not sections:
            sections.append({"chapter": None, "title": "", "lines": []})

        skip = 0
        for i, line in enumerate(lines):
            if skip:
                skip -= 1
                continue
            head = RUNNING_HEAD.match(line)
            if line in noise or (head and int(head[1] or head[2]) == printed):
                continue
            heading = HEADING.match(line)
            if heading and (not toc or int(heading[1].split(".")[0]) == chapter):
                title = heading[2]
                while skip < 2 and i + skip + 1 < len(lines):
                    following = lines[i + skip + 1]
                    if not _heading_continues(title, following):
                        break
                    title += " " + following
                    skip += 1
                title = title.capitalize() if title.isupper() else title
                sections.append(
                    {"chapter": chapter, "title": f"{heading[1]} {title}", "lines": []}
                )
            elif line.lower() in EXERCISES:
                sections.append({"chapter": chapter, "title": "Exercises", "lines": []})
            else:
                sections[-1]["lines"].append((line, index + 1, printed))

    parsed = ParsedDocument(doc_id, name, len(pages), {n: t for n, (t, _) in toc.items()})
    _chunk(parsed, sections)
    for index, found in enumerate(drawings):
        for label, caption, image in found:
            _add_figure(parsed, label, caption, image, printed_pages[index], index + 1)
    if not parsed.children:
        raise IngestError("No usable text was found in this PDF.")
    return parsed


def _add_figure(
    parsed: ParsedDocument, label: str, caption: str, image: bytes, page: int, pdf_page: int
) -> None:
    """Link a figure to the passages that discuss it, and make its caption searchable."""
    if any(f.label == label and f.caption == caption for f in parsed.figures):
        return  # the PDF repeats a page
    mention = re.compile(rf"Fig(?:ure|s)?\.?\s*{re.escape(label)}(?!\d)", re.I)
    linked = [p for p in parsed.parents if mention.search(p.page_content)]
    linked = linked or [p for p in parsed.parents if p.metadata["pdf_page"] == pdf_page]
    if not linked:
        return  # front matter or exercises: nothing explains it
    # The passage nearest to the drawing explains it best.
    linked.sort(key=lambda p: abs(p.metadata["pdf_page"] - pdf_page))
    meta = linked[0].metadata
    figure = Figure(
        f"{parsed.doc_id}-f{len(parsed.figures)}", parsed.doc_id, label, caption,
        meta["chapter"], page, [p.metadata["parent_id"] for p in linked[:3]], image,
    )
    parsed.figures.append(figure)
    if caption:
        trail = " > ".join(filter(None, [meta["chapter_title"] or parsed.name, meta["section"]]))
        parsed.children.append(Document(
            f"{trail}\nDiagram: {caption}",
            metadata={**meta, "chunk_id": figure.figure_id},
        ))


def _chunk(parsed: ParsedDocument, sections: list[dict]) -> None:
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.PARENT_CHARS, chunk_overlap=0, add_start_index=True,
        separators=SEPARATORS, keep_separator="end",
    )
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHILD_CHARS, chunk_overlap=config.CHILD_OVERLAP,
        separators=SEPARATORS, keep_separator="end",
    )
    for section in sections:
        # Exercises ask questions without answering them, so they cannot ground a quiz.
        if section["title"] == "Exercises" or not section["lines"]:
            continue
        text, starts = "", []
        for line, pdf_page, printed in section["lines"]:
            starts.append((len(text), pdf_page, printed))
            text += line + " "
        chapter = section["chapter"]
        chapter_title = parsed.chapters.get(chapter, "")
        trail = " > ".join(filter(None, [chapter_title or parsed.name, section["title"]]))

        for piece in parent_splitter.create_documents([text]):
            if len(piece.page_content) < 80:
                continue
            begin = piece.metadata["start_index"]
            _, pdf_page, printed = [s for s in starts if s[0] <= begin][-1]
            finish = begin + len(piece.page_content)
            # Where later pages start inside this passage, so a quote can be cited exactly.
            breaks = sorted({
                page: offset - begin for offset, _, page in reversed(starts)
                if begin < offset < finish and page != printed
            }.items())
            parent_id = f"{parsed.doc_id}-{len(parsed.parents)}"
            metadata = {
                "parent_id": parent_id, "doc_id": parsed.doc_id, "source": parsed.name,
                "chapter": chapter, "chapter_title": chapter_title,
                "section": section["title"], "page": printed, "pdf_page": pdf_page,
            }
            parsed.parents.append(
                Document(piece.page_content, metadata={**metadata, "page_breaks": breaks})
            )
            for n, child in enumerate(child_splitter.split_text(piece.page_content)):
                # Contextual header: the chunk still says what it is about on its own.
                parsed.children.append(Document(
                    f"{trail}\n{child}", metadata={**metadata, "chunk_id": f"{parent_id}-{n}"},
                ))
