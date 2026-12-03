"""The web UI as a user meets it, in a real browser."""

from __future__ import annotations

import re

from playwright.sync_api import Page, expect


def test_page_opens_with_its_heading_and_question_box(page: Page, server_url: str) -> None:
    page.goto(server_url)

    expect(page).to_have_title("RAGnosis")
    expect(page.get_by_role("heading", name="RAGnosis")).to_be_visible()
    expect(page.get_by_role("button", name="Ask")).to_be_enabled()


def test_asking_shows_the_answer_and_its_cited_source(page: Page, server_url: str) -> None:
    page.goto(server_url)
    page.get_by_role("textbox", name="Question").fill("How did Blackbeard die?")
    page.get_by_role("button", name="Ask").click()

    # The answer has no role or label of its own, so it is found by its id.
    expect(page.locator("#answer")).to_have_text("Blackbeard was killed at Ocracoke in 1718 [1].")
    expect(page.get_by_text(re.compile(r"^Answered in \d"))).to_be_visible()
    expect(page.get_by_role("heading", name="Sources")).to_be_visible()

    source = page.get_by_role("link", name="Blackbeard › Death")
    expect(source).to_have_attribute("href", "https://en.wikipedia.org/wiki/Blackbeard")
    expect(source).to_have_attribute("target", "_blank")
    expect(page.get_by_role("button", name="Ask")).to_be_enabled()


def test_answers_are_short_until_another_length_is_chosen(page: Page, server_url: str) -> None:
    page.goto(server_url)

    expect(page.get_by_role("radio", name="Short")).to_be_checked()
    expect(page.get_by_role("radio", name="Detailed")).not_to_be_checked()


def test_the_chosen_length_is_remembered_after_a_reload(page: Page, server_url: str) -> None:
    page.goto(server_url)
    page.get_by_role("radio", name="Detailed").check()

    # The page keeps the choice in the browser's own storage, not on the server.
    assert page.evaluate("localStorage.getItem('ragnosis.answer-length')") == "detailed"

    page.reload()

    expect(page.get_by_role("radio", name="Detailed")).to_be_checked()
    expect(page.get_by_role("radio", name="Short")).not_to_be_checked()
