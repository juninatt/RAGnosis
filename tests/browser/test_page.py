"""The web UI as a user meets it, in a real browser."""

from __future__ import annotations

import re

from playwright.sync_api import Page, expect

from ragnosis.llm import LLMUnavailableError

from .fake_model import ANSWER, FIRST_WORDS, FakeModel


def ask(page: Page, question: str) -> None:
    page.get_by_role("textbox", name="Question").fill(question)
    page.get_by_role("button", name="Ask").click()


def expect_error(page: Page, message: str) -> None:
    """The message is shown as an error, and the user can ask again."""
    status = page.get_by_role("status")
    expect(status).to_have_text(message)
    expect(status).to_have_class("error")
    expect(page.get_by_role("button", name="Ask")).to_be_enabled()


def test_page_opens_with_its_heading_and_question_box(page: Page, server_url: str) -> None:
    page.goto(server_url)

    expect(page).to_have_title("RAGnosis")
    expect(page.get_by_role("heading", name="RAGnosis")).to_be_visible()
    expect(page.get_by_role("button", name="Ask")).to_be_enabled()


def test_asking_shows_the_answer_and_its_cited_source(page: Page, server_url: str) -> None:
    page.goto(server_url)
    ask(page, "How did Blackbeard die?")

    # The answer has no role or label of its own, so it is found by its id.
    expect(page.locator("#answer")).to_have_text(ANSWER)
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


def test_a_model_error_is_shown_and_the_user_can_ask_again(
    page: Page, server_url: str, model: FakeModel
) -> None:
    model.error = LLMUnavailableError("Ollama is not running")
    page.goto(server_url)
    ask(page, "How did Blackbeard die?")

    expect_error(page, "Ollama is not running")
    expect(page.locator("#answer")).to_be_empty()
    expect(page.get_by_role("heading", name="Sources")).to_be_hidden()


def test_a_second_question_is_refused_until_the_first_is_answered(
    page: Page, server_url: str, model: FakeModel
) -> None:
    model.pause()
    page.goto(server_url)
    ask(page, "How did Blackbeard die?")

    # The first words are shown while the model is still writing.
    expect(page.locator("#answer")).to_have_text(FIRST_WORDS)
    expect(page.get_by_role("status")).to_have_text("Writing the answer…")
    expect(page.get_by_role("button", name="Ask")).to_be_disabled()

    second_tab = page.context.new_page()
    second_tab.goto(server_url)
    ask(second_tab, "Who was Anne Bonny?")
    expect_error(second_tab, "Another question is being answered; try again when it is done")

    model.resume()
    expect(page.locator("#answer")).to_have_text(ANSWER)
    expect(page.get_by_role("button", name="Ask")).to_be_enabled()

    ask(second_tab, "Who was Anne Bonny?")
    expect(second_tab.locator("#answer")).to_have_text(ANSWER)


def test_losing_contact_with_the_server_is_explained(page: Page, server_url: str) -> None:
    page.goto(server_url)
    # The browser drops the request, as if the server had stopped.
    page.route("**/api/ask", lambda route: route.abort())
    ask(page, "How did Blackbeard die?")

    expect_error(page, "Lost contact with the RAGnosis server. Is it still running?")
