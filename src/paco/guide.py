"""PAC's user guide as the chat reads it: a Markdown file, a `## ` section a page of PAC (a name two
apps' pages share said with its app's), found by its title whatever its case and spaces."""

from pathlib import Path

# A page's heading in the guide.
PAGE_HEADING = "## "


def page_key(page: str) -> str:
    """A page's title as the guide matches it: its spaces at its ends and its case aside."""
    return page.strip().casefold()


def sections(guide_file: Path) -> dict[str, str]:
    """Each page of the guide in `guide_file`, by its title: its text up to the next page, its
    subsections in it; what comes before the first page, the guide's own, left out."""
    pages: dict[str, list[str]] = {}
    lines: list[str] | None = None
    for line in guide_file.read_text(encoding="utf-8").splitlines():
        if line.startswith(PAGE_HEADING):
            lines = pages.setdefault(line.removeprefix(PAGE_HEADING).strip(), [])
        elif lines is not None:
            lines.append(line)
    return {title: "\n".join(text).strip() for title, text in pages.items()}


def section(guide_file: Path | None, page: str) -> str:
    """The text of `page` (as page_key matches it) in the guide in `guide_file`. ValueError: no
    guide, or none where it is said to be (its path not said: the model reads it); a page the
    guide lacks, its pages named."""
    if guide_file is None:
        raise ValueError("The host gave PACo no guide to PAC's pages.")
    if not guide_file.is_file():
        raise ValueError("The guide to PAC's pages the host names is not there.")
    pages = sections(guide_file)
    found = {page_key(title): text for title, text in pages.items()}
    if page_key(page) not in found:
        raise ValueError(f"No page '{page.strip()}' in PAC's guide. Its pages: {', '.join(pages)}.")
    return found[page_key(page)]
