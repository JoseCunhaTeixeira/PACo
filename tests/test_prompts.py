"""The prompts the model reads, from their files: a change to one is a reviewed change, with a
new version the turns log."""

import anyio

from paco import prompts, server
from paco.agent.loop import ROLE

# The prompts' version: update it with the prompt, once its change is reviewed.
VERSION = "prompts-38305a15"


def test_the_prompts_version_is_the_one_reviewed() -> None:
    assert prompts.version() == VERSION


def test_every_prompt_comes_from_its_file() -> None:
    assert prompts.prompt("role") == ROLE
    assert prompts.prompt("instructions") == server.server.instructions
    for name in prompts.NAMES:
        # A paragraph or a list item on one line, as the model reads it.
        lines = prompts.prompt(name).splitlines()
        assert all(len(line) > 60 or not line or line.startswith("#") for line in lines), name


def test_the_role_sends_the_user_to_pacs_pages_by_their_names() -> None:
    # PAC's tests check the other side: these are its menu's pages.
    for app, pages in prompts.PAC_PAGES.items():
        assert app in ROLE, app
        for page in pages:
            # A name two apps' pages carry, said with its app's.
            shared = sum(page in others for others in prompts.PAC_PAGES.values()) > 1
            assert (f"{app}'s {page}" if shared else page) in ROLE, (app, page)


def test_the_role_names_the_chats_own_page_with_its_choosing_page() -> None:
    # Asked how the picks work, the model reads this page's guide, not the Dispersion picking's.
    assert "AI agent" in prompts.PAC_PAGES["Processing"]
    assert "choosing page" in ROLE


def test_the_role_keeps_its_tools_and_files_out_of_its_answers() -> None:
    # The user knows the pages' words, not the tools' (`fix_picks`) nor PACo's folders.
    assert "never a tool's name nor a file's" in ROLE


def test_the_role_reads_a_page_in_pacs_guide_before_explaining_it() -> None:
    # How a page works comes from PAC's guide, which follows PAC, not from what the model recalls.
    assert "`guide`" in ROLE


def test_the_role_names_every_asking_tool() -> None:
    # Each answer of the user's at a question goes to one of them.
    for tool in server.ASKING_TOOLS:
        assert f"`{tool}`" in ROLE, tool


def test_the_instructions_name_every_tool_of_the_server() -> None:
    tools = [tool.name for tool in anyio.run(server.server.list_tools)]

    assert tools
    for tool in tools:
        assert tool in prompts.prompt("instructions"), tool
