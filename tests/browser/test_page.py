"""The web UI as a user meets it, in a real browser."""

from __future__ import annotations

from playwright.sync_api import Page, expect


def test_page_opens_with_its_heading_and_question_box(page: Page, server_url: str) -> None:
    page.goto(server_url)

    expect(page).to_have_title("RAGnosis")
    expect(page.get_by_role("heading", name="RAGnosis")).to_be_visible()
    expect(page.get_by_role("button", name="Ask")).to_be_enabled()
