"""Regression: transient ESRCH from a shared LocalEnvironment search is retried once."""
from __future__ import annotations

import errno
import json

from tools.builtin.files import tool as file_tools


class _FakeResult:
    matches = []
    truncated = False
    total_count = 0

    def to_dict(self, densify=True):
        return {"matches": [], "total_count": 0, "truncated": False}


def test_search_tool_retries_once_on_esrch(monkeypatch):
    calls = {"n": 0}

    class _FakeOps:
        def search(self, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise OSError(errno.ESRCH, "No such process")
            return _FakeResult()

        def hidden_match_counts(self, *args, **kwargs):
            return {}

    monkeypatch.setattr(file_tools, "_get_file_ops", lambda task_id="default": _FakeOps())
    monkeypatch.setattr(file_tools, "_filter_read_blocked_search_results", lambda result, paths: 0)
    monkeypatch.setattr(file_tools, "_check_not_found_cache", lambda *a, **kw: None)
    monkeypatch.setattr(file_tools, "get_read_block_error", lambda path: None)

    out = json.loads(file_tools.search_tool("needle", path=".", task_id="t-esrch"))
    assert out["total_count"] == 0
    assert calls["n"] == 2
