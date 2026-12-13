"""Build a standalone Hugging Face Static Space from the competition write-up."""

import argparse
import re
import shutil
from pathlib import Path
from urllib.parse import urlsplit

from latex2mathml.converter import convert
from markdown_it import MarkdownIt
from mdit_py_plugins.dollarmath import dollarmath_plugin

SPACE = Path(__file__).resolve().parent
COMPETITION = SPACE.parent
SOURCE_URL = "https://github.com/TurboFreeze/halo/blob/work/competition/"


def render_writeup():
    markdown = MarkdownIt("commonmark").enable("table")
    markdown.use(dollarmath_plugin, renderer=lambda tex, options: convert(
        tex, display="block" if options.get("display_mode") else "inline"
    ))
    source = (COMPETITION / "WRITEUP.md").read_text()
    source = source.replace("\nDraft for editorial review\n", "")
    tokens = markdown.parse(source)
    figures = set()
    for index, token in enumerate(tokens):
        if token.type == "heading_open":
            title = tokens[index + 1].content
            anchor = re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
            token.attrSet("id", anchor)
        for child in token.children or []:
            if child.type == "link_open":
                href = child.attrGet("href")
                if not urlsplit(href).scheme and not href.startswith("#"):
                    child.attrSet("href", SOURCE_URL + href)
            if child.type == "image":
                figures.add(child.attrGet("src"))
                child.attrSet("loading", "lazy")
    return markdown.renderer.render(tokens, markdown.options, {}), figures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    body, figures = render_writeup()
    heading = '<h2 id="where-the-models-answers-landed">'
    if heading not in body:
        raise ValueError("Could not locate the prediction outcomes section")
    body = body.replace(heading, (SPACE / "explorer.html").read_text() + heading, 1)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / "README.md").write_text(
        "---\ntitle: Multi-hop Lookup in Inkling 2 Mini\n"
        "emoji: 🐧\ncolorFrom: blue\ncolorTo: red\nsdk: static\napp_file: index.html\n---\n"
    )
    (output / "index.html").write_text(f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Multi-hop Lookup in Inkling 2 Mini</title>
<link rel="stylesheet" href="style.css">
</head>
<body><main><article>
{body}
</article></main>
<script src="explorer.js" defer></script>
<script src="walkthrough.js" defer></script>
</body>
</html>
""")
    for asset in ("style.css", "explorer.js", "walkthrough.js", "results.json"):
        shutil.copyfile(SPACE / asset, output / asset)
    for figure in figures:
        destination = output / figure
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(COMPETITION / figure, destination)


if __name__ == "__main__":
    main()
