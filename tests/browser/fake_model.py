"""A stand-in for the index and the language model that a test can steer."""

from __future__ import annotations

import threading
from collections.abc import Callable

from factories import make_chunk

from ragnosis.answer import Answer, AnswerLength
from ragnosis.vector_store import SearchResult

FIRST_WORDS = "Blackbeard was killed"
ANSWER = f"{FIRST_WORDS} at Ocracoke in 1718 [1]."

# Only reached if a test forgets to let the answer finish.
MAX_PAUSE_SECONDS = 30.0


class FakeModel:
    """Streams a fixed answer that cites one passage, as the real one would.

    Set ``error`` to make it fail, or call ``pause`` to make it stop after its
    first words until ``resume`` is called.
    """

    def __init__(self) -> None:
        self.error: Exception | None = None
        self._may_finish = threading.Event()
        self._may_finish.set()

    def pause(self) -> None:
        self._may_finish.clear()

    def resume(self) -> None:
        self._may_finish.set()

    def reset(self) -> None:
        self.error = None
        self.resume()

    def __call__(
        self, question: str, k: int, length: AnswerLength, on_text: Callable[[str], None]
    ) -> Answer:
        if self.error is not None:
            raise self.error
        on_text(FIRST_WORDS)
        self._may_finish.wait(MAX_PAUSE_SECONDS)
        on_text(ANSWER.removeprefix(FIRST_WORDS))
        passage = SearchResult(make_chunk(article_title="Blackbeard", section="Death"), 0.9)
        return Answer(question, ANSWER, [passage])
