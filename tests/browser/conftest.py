"""Run the web UI in a real browser: the page's JavaScript only runs there.

The server is the real app from ``ragnosis.web`` with a fake model,
so the tests need no index, no models and no Ollama, and every answer is the
same. It runs in a background thread on a free port for the whole session.

The browser is Microsoft Edge, which Windows already has and which is signed,
so Windows Smart App Control does not block it the way it can block the
Chromium that Playwright otherwise downloads.
"""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator
from typing import Any

import pytest
import uvicorn

from ragnosis.web import create_app

from .fake_model import FakeModel

STARTUP_SECONDS = 10.0


@pytest.fixture(scope="session")
def shared_model() -> FakeModel:
    """The one model behind the server; tests steer it through ``model``."""
    return FakeModel()


@pytest.fixture
def model(shared_model: FakeModel) -> Iterator[FakeModel]:
    """The server's model, back to normal after the test even if it failed."""
    yield shared_model
    shared_model.reset()


@pytest.fixture(scope="session")
def server_url(shared_model: FakeModel) -> Iterator[str]:
    """The address of the running web UI, such as ``http://127.0.0.1:53124``."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))  # port 0: the system picks a free one
        port = probe.getsockname()[1]
    config = uvicorn.Config(
        create_app(shared_model), host="127.0.0.1", port=port, log_level="warning"
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.monotonic() + STARTUP_SECONDS
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            pytest.fail("The web UI did not start")
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"

    server.should_exit = True
    thread.join(STARTUP_SECONDS)


@pytest.fixture(scope="session")
def browser_type_launch_args(browser_type_launch_args: dict[str, Any]) -> dict[str, Any]:
    """Launch Microsoft Edge instead of Playwright's own Chromium."""
    return {**browser_type_launch_args, "channel": "msedge"}
