"""How the web UI looks in light and dark mode and on a phone."""

from __future__ import annotations

import re
from typing import Literal

import pytest
from playwright.sync_api import Locator, Page, ViewportSize, expect

from .fake_model import ANSWER
from .steps import ask

# The least contrast WCAG 2 level AA asks for between text and its background.
READABLE_CONTRAST = 4.5
PHONE: ViewportSize = {"width": 375, "height": 812}


def brightness(element: Locator, css_property: str) -> float:
    """How bright a colour looks, from 0 (black) to 1 (white), as WCAG defines it."""
    colour = element.evaluate("(node, name) => getComputedStyle(node)[name]", css_property)
    red, green, blue = (int(part) / 255 for part in re.findall(r"\d+", colour)[:3])

    def linear(part: float) -> float:
        return part / 12.92 if part <= 0.04045 else ((part + 0.055) / 1.055) ** 2.4

    return 0.2126 * linear(red) + 0.7152 * linear(green) + 0.0722 * linear(blue)


def contrast(text: Locator, background: Locator) -> float:
    """WCAG contrast, from 1 (the same colour) to 21 (black on white)."""
    darker, lighter = sorted((brightness(text, "color"), brightness(background, "backgroundColor")))
    return (lighter + 0.05) / (darker + 0.05)


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_page_follows_the_colour_mode_and_stays_readable(
    page: Page, server_url: str, mode: Literal["light", "dark"]
) -> None:
    page.emulate_media(color_scheme=mode)
    page.goto(server_url)
    ask(page, "How did Blackbeard die?")
    expect(page.locator("#answer")).to_have_text(ANSWER)
    expect(page.get_by_role("button", name="Ask")).to_be_enabled()

    body = page.locator("body")
    if mode == "dark":
        assert brightness(body, "backgroundColor") < 0.1
    else:
        assert brightness(body, "backgroundColor") > 0.9

    button = page.get_by_role("button", name="Ask")
    assert contrast(button, button) >= READABLE_CONTRAST
    for text in (
        page.locator("#answer"),
        page.get_by_text("Answers cite their sources."),
        page.get_by_text(re.compile(r"^Answered in \d")),
        page.get_by_role("link", name="Blackbeard › Death"),
    ):
        assert contrast(text, body) >= READABLE_CONTRAST


def test_page_fits_a_phone_without_sideways_scroll(page: Page, server_url: str) -> None:
    page.set_viewport_size(PHONE)
    page.goto(server_url)
    ask(page, "How did Blackbeard die?")
    expect(page.locator("#answer")).to_have_text(ANSWER)
    expect(page.get_by_role("button", name="Ask")).to_be_enabled()

    page_width = page.evaluate("document.documentElement.scrollWidth")
    assert page_width <= PHONE["width"]
    expect(page.get_by_role("textbox", name="Question")).to_be_in_viewport(ratio=1)
    expect(page.get_by_role("button", name="Ask")).to_be_in_viewport(ratio=1)
    expect(page.get_by_role("link", name="Blackbeard › Death")).to_be_in_viewport(ratio=1)
