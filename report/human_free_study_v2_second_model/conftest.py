"""Shared test setup: no provider keys and no network, for every test in this folder."""
import socket

import pytest

PROVIDER_VARIABLES = (
    "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "ANTHROPIC_API_KEY",
    "ALPACA_API_KEY", "ALPACA_SECRET_KEY", "APCA_API_KEY_ID", "APCA_API_SECRET_KEY",
)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    for name in PROVIDER_VARIABLES:
        monkeypatch.delenv(name, raising=False)

    def refuse(*args, **kwargs):
        raise RuntimeError("Network access is blocked in the study tests")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "registered_constants: run with this arm's registered prices and spend bounds, not the scenario ones")


@pytest.fixture(autouse=True)
def scenario_constants(request, monkeypatch):
    """The spend scenarios in these tests were written for one fixed set of prices and bounds.

    They check the arithmetic, which does not depend on the figures. Tests marked
    `registered_constants` run without this fixture and check this arm's registered figures.
    """
    if request.node.get_closest_marker("registered_constants"):
        return
    import attempt_log
    import collect_logged
    import logged_client

    monkeypatch.setitem(attempt_log.PRICE_PER_MILLION, "input", 0.75)
    monkeypatch.setitem(attempt_log.PRICE_PER_MILLION, "output", 4.50)
    monkeypatch.setattr(logged_client, "WORST_CASE_PER_REQUEST", 0.60)
    for module in (logged_client, collect_logged):
        monkeypatch.setattr(module, "MAX_ESTIMATED_COST", 15.00)
        monkeypatch.setattr(module, "AUTHORIZED_TOTAL", 35.00)
