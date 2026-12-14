"""PAC's user guide as PACo reads it (paco.guide): a section a page, found by its title whatever
its case and spaces, an unknown page refused with the guide's pages, no guide said."""

from pathlib import Path

import pytest

from paco.guide import page_key, section, sections

GUIDE = """# PAC's guide

What PAC's pages do.

## Dispersion picking

Pick.

### Lasso

Draw.

## Processing's Visualization

See.

## Modeling's Visualization

Look.
"""


def _guide(folder: Path) -> Path:
    path = folder / "guide.md"
    path.write_text(GUIDE, encoding="utf-8")
    return path


def test_the_guide_s_sections_are_its_pages(tmp_path: Path) -> None:
    # What comes before the first page is the guide's own; a page's subsections are its.
    assert sections(_guide(tmp_path)) == {
        "Dispersion picking": "Pick.\n\n### Lasso\n\nDraw.",
        "Processing's Visualization": "See.",
        "Modeling's Visualization": "Look.",
    }


def test_a_page_is_found_whatever_its_case_and_spaces(tmp_path: Path) -> None:
    guide = _guide(tmp_path)

    assert section(guide, " dispersion PICKING ") == "Pick.\n\n### Lasso\n\nDraw."
    assert section(guide, "PROCESSING'S VISUALIZATION") == "See."
    assert page_key(" Dispersion PICKING ") == page_key("dispersion picking")


def test_a_page_the_guide_lacks_is_refused_with_its_pages(tmp_path: Path) -> None:
    # A name two apps' pages share, too: the guide says each with its app's.
    with pytest.raises(ValueError) as refused:
        section(_guide(tmp_path), "Visualization")

    assert str(refused.value) == (
        "No page 'Visualization' in PAC's guide. Its pages: Dispersion picking, Processing's "
        "Visualization, Modeling's Visualization."
    )


def test_no_guide_is_said(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no guide"):
        section(None, "Dispersion picking")
    # Named but missing (a package without it): said so, its path not given to the model.
    with pytest.raises(ValueError) as missing:
        section(tmp_path / "guide.md", "Dispersion picking")
    assert str(missing.value) == "The guide to PAC's pages the host names is not there."
