"""Turns the website's PHP content files into short passages for searching.

Usage: python build_passages.py /path/to/site/Dev

Only the published page copy in Dev/content is read. Nothing in the site
folder is changed. You only need to run this again when the site text changes.
"""
import json
import re
import sys
from datetime import date
from pathlib import Path

# Pages that hold no customer answers, or only repeat other pages.
SKIP = {"home", "gallery", "privacy-policy", "in-the-media"}
# Sections that only list form fields.
SKIP_HEADINGS = {"The Form", "Contact Form"}

TOKEN = re.compile(
    r"""\s+|//[^\n]*|/\*.*?\*/"""                       # spaces and comments
    r"""|(?P<str>'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")"""  # quoted text
    r"""|(?P<arrow>=>)|(?P<sym>[\[\],;])|(?P<word>[\w.]+)""",
    re.S,
)


def parse_php(source):
    """Reads the `return [...]` array of a content file into Python."""
    source = source[re.search(r"^return\s*\[", source, re.M).end() - 1:]
    tokens, at = [], 0
    while at < len(source):
        m = TOKEN.match(source, at)
        if not m:
            raise ValueError(f"cannot read: {source[at:at + 60]!r}")
        if m.lastgroup:
            tokens.append((m.lastgroup, m.group()))
        at = m.end()
    tokens.reverse()

    def value():
        kind, text = tokens.pop()
        if kind == "str":
            return re.sub(r"\\(['\"\\])", r"\1", text[1:-1])
        if text != "[":
            return text
        items, named = [], {}
        while tokens[-1][1] != "]":
            item = value()
            if tokens[-1][0] == "arrow":
                tokens.pop()
                named[item] = value()
            else:
                items.append(item)
            if tokens[-1][1] == ",":
                tokens.pop()
        tokens.pop()
        return named or items

    return value()


def clean(text):
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text).replace("**", "")
    return text.replace("{years}", str(date.today().year - 1974))


def block_text(block):
    """Plain text of one content block. Link blocks are navigation, so skip."""
    kind = block.get("type")
    if kind in ("p", "arrow"):
        return clean(block.get("text", ""))
    if kind in ("ul", "ol"):
        return "; ".join(clean(i) for i in block["items"]) + "."
    if kind == "table":
        head = block["head"]
        # "Length: Imperial 19 ft, Metric 5.79 m" keeps each number with its label.
        return " ".join(
            f"{clean(row[0])}: "
            + ", ".join(f"{h} {clean(c)}" for h, c in zip(head[1:], row[1:]))
            + "."
            for row in block["rows"]
        )
    if kind == "cards":
        return " ".join(
            f"{clean(c.get('title', ''))}: {clean(c.get('text', ''))}"
            for c in block["items"]
        )
    return ""


def page_passages(page):
    title = clean(page["hero"]["h1"])

    def passage(heading, text):
        # The page title goes into every passage, because a line such as
        # "Length: 19 ft" means nothing without the model's name.
        return f"{title}. {heading}. {text}".replace("?.", "?")

    if page["hero"].get("lead"):
        yield passage("Overview", clean(page["hero"]["lead"]))
    for section in page.get("sections", []):
        heading, texts = clean(section.get("heading", "")), []
        if heading in SKIP_HEADINGS:
            continue
        for block in section.get("blocks", []):
            if block.get("type") == "h3":     # a sub-heading starts a new passage
                if texts:
                    yield passage(heading, " ".join(texts))
                heading, texts = clean(block["text"]), []
            elif text := block_text(block):
                texts.append(text)
        if texts:
            yield passage(heading, " ".join(texts))
    groups = [page.get("faq") or []] + [g["items"] for g in page.get("faq_groups") or []]
    for group in groups:
        for item in group:
            yield passage(clean(item["q"]), clean(item["a"]))


def main():
    content = Path(sys.argv[1]) / "content"
    passages = []
    for file in sorted(content.rglob("*.php")):
        if file.stem in SKIP:
            continue
        page = str(file.relative_to(content).with_suffix(""))
        for text in page_passages(parse_php(file.read_text(encoding="utf-8"))):
            passages.append({"id": len(passages), "page": page, "text": text})
    out = Path(__file__).parent / "data" / "passages.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(passages, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(passages)} passages from {len({p['page'] for p in passages})} pages")


if __name__ == "__main__":
    main()
