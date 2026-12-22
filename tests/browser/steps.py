"""What a user does on the page, shared by the browser tests."""

from __future__ import annotations

from playwright.sync_api import Page


def ask(page: Page, question: str) -> None:
    page.get_by_role("textbox", name="Question").fill(question)
    page.get_by_role("button", name="Ask").click()
