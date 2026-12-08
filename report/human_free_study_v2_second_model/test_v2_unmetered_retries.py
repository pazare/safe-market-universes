"""Offline regression for per-request reservations when the SDK retries an unread HTTP 200.

Written by the Codex thread in its review of the first freeze of this arm (3aefa0f4), where both cases failed.

From the Trading Simulation repo, give PYTHONPATH both report/human_free_study_v2_second_model
and the repo root. Run pytest with -B and -p no:cacheprovider. No provider credentials are used.
"""
import json

import httpx
import pytest

from attempt_log import AttemptLog
from logged_client import LoggedClient, TransportFailure
from src.benchmark.models import BenchmarkStrategyPayload
from test_v2_logged_client import VOTE, ask, attach, body, ends, register


class UnreadSuccess(httpx.SyncByteStream):
    def __init__(self, request):
        self.request = request

    def __iter__(self):
        raise httpx.ReadTimeout("synthetic timeout after HTTP 200 headers", request=self.request)


@pytest.mark.parametrize("unread", [1, 3])
def test_each_unmetered_response_keeps_its_own_reservation(tmp_path, unread, monkeypatch):
    import socket

    def offline(*args, **kwargs):
        raise AssertionError("Network disabled during this test")

    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.setattr(socket, "getaddrinfo", offline)
    model = "gpt-6-luna"
    requests = []

    def provider(request):
        requests.append(request)
        number = len(requests)
        if number <= unread:
            return httpx.Response(200, stream=UnreadSuccess(request), request=request)
        record = body(json.dumps(VOTE), model=model, number=number)
        record["reasoning"]["effort"] = "medium"
        return httpx.Response(200, json=record, request=request)

    log = AttemptLog(tmp_path / "attempts.jsonl")
    client = LoggedClient(log, register(), model_alias=model, pinned_snapshot=model,
                          schema=BenchmarkStrategyPayload, reasoning_effort="medium")
    attach(client, provider)
    if unread == 3:
        with pytest.raises(TransportFailure):
            ask(client, model=model)
    else:
        ask(client, model=model)
    entry, = ends(log)
    assert len(requests) == (3 if unread == 3 else 2)
    assert entry["held_requests"] == unread
