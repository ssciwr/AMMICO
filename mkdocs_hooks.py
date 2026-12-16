"""MkDocs hook: include the README of ammico-models in the documentation.

The README stays the only source for these instructions. It is downloaded on every
build and replaces the marker in ``docs/run_models.md``.
"""

import logging
import os
import re
import urllib.request

REPO_URL = "https://github.com/ssciwr/ammico-models"
README_URL = "https://raw.githubusercontent.com/ssciwr/ammico-models/main/README.md"
MARKER = "<!-- ammico-models-readme -->"

log = logging.getLogger("mkdocs.hooks.ammico_models")
_readme: str | None = None


def convert_readme(text: str) -> str:
    """Adapt GitHub-flavored Markdown for use inside an MkDocs page."""
    # the page has its own title
    text = re.sub(r"\A\s*# .+\n", "", text)

    # "> [!WARNING]" boxes become admonitions
    def admonition(match: re.Match) -> str:
        body = re.sub(r"^> ?", "", match["body"], flags=re.MULTILINE).rstrip("\n")
        indented = "\n".join(f"    {line}".rstrip() for line in body.split("\n"))
        return f"!!! {match['kind'].lower()}\n\n{indented}\n"

    text = re.sub(
        r"^> \[!(?P<kind>\w+)\][ \t]*\n(?P<body>(?:^>.*(?:\n|\Z))+)",
        admonition,
        text,
        flags=re.MULTILINE,
    )
    # relative links point into the ammico-models repository
    return re.sub(
        r"\]\((?!https?://|#|mailto:)(?:\./)?([^)\s]+)\)",
        rf"]({REPO_URL}/blob/main/\1)",
        text,
    )


def _load_readme() -> str:
    global _readme
    if _readme is None:
        try:
            with urllib.request.urlopen(README_URL, timeout=20) as response:
                _readme = convert_readme(response.read().decode("utf-8"))
        except OSError as exc:
            # never publish an incomplete page, but allow working offline
            if os.environ.get("CI"):
                raise
            log.warning("Could not download the ammico-models README: %s", exc)
            return f"See the [ammico-models repository]({REPO_URL})."
    return _readme


def on_page_markdown(markdown: str, **kwargs) -> str:
    if MARKER in markdown:
        return markdown.replace(MARKER, _load_readme())
    return markdown
