"""Tool-call leak recovery in ChatCompletionsTransport.normalize_response.

Some models behind OpenAI-compatible proxies occasionally emit the whole assistant-message
envelope -- ``{"content": "", "tool_calls": [{"name": ..., "arguments": ...}]}`` -- as plain
TEXT instead of a structured tool call. Without recovery the turn ends ``finish_reason=stop``
and the raw JSON is delivered to the user; on the Infoflow gateway a leaked
``terminal``/``get_diff_content`` envelope was posted three times into a work group
(2026-11-26). The transport reparses a clean envelope into real tool calls; ordinary prose
that merely mentions ``tool_calls`` must be left untouched.
"""

import json
from types import SimpleNamespace

import pytest

from agent.transports import get_transport


@pytest.fixture
def transport():
    import agent.transports.chat_completions  # noqa: F401
    return get_transport("chat_completions")


def _resp(content, tool_calls=None):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls, reasoning_content=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=None)


# The exact envelope the bot leaked into the group on 2026-11-26.
_LEAKED = json.dumps({
    "content": "",
    "tool_calls": [{
        "name": "terminal",
        "arguments": json.dumps({"command": "icode api get_diff_content --repo baidu/maps/x", "timeout": 60}),
    }],
})


class TestLeakedEnvelopeRecovery:
    def test_flat_envelope_recovered(self, transport):
        nr = transport.normalize_response(_resp(_LEAKED))
        assert nr.finish_reason == "tool_calls"
        assert nr.tool_calls and len(nr.tool_calls) == 1
        tc = nr.tool_calls[0]
        assert tc.name == "terminal"
        # arguments survive as a JSON string the executor can json.loads.
        assert json.loads(tc.arguments)["timeout"] == 60
        # The JSON blob must NOT be surfaced as assistant text.
        assert nr.content == ""

    def test_dict_arguments_serialised(self, transport):
        env = json.dumps({"content": "", "tool_calls": [{"name": "read_file", "arguments": {"path": "a.py"}}]})
        nr = transport.normalize_response(_resp(env))
        assert nr.finish_reason == "tool_calls"
        assert json.loads(nr.tool_calls[0].arguments) == {"path": "a.py"}

    def test_openai_wire_shape_recovered(self, transport):
        env = json.dumps({"tool_calls": [{"id": "call_1", "function": {"name": "f", "arguments": "{}"}}]})
        nr = transport.normalize_response(_resp(env))
        assert nr.finish_reason == "tool_calls"
        assert nr.tool_calls[0].name == "f" and nr.tool_calls[0].id == "call_1"

    def test_multiple_calls_recovered(self, transport):
        env = json.dumps({"tool_calls": [{"name": "a", "arguments": {}}, {"name": "b", "arguments": {}}]})
        nr = transport.normalize_response(_resp(env))
        assert [tc.name for tc in nr.tool_calls] == ["a", "b"]


class TestNoFalsePositives:
    def test_structured_tool_calls_untouched(self, transport):
        tc = SimpleNamespace(id="call_x", type="function",
                             function=SimpleNamespace(name="terminal", arguments='{"command": "ls"}'))
        nr = transport.normalize_response(_resp("some text", tool_calls=[tc]))
        assert nr.tool_calls[0].name == "terminal"
        assert nr.content == "some text"  # real content preserved when a real call is present

    def test_plain_prose_not_recovered(self, transport):
        text = 'The response has a "tool_calls" array; here is how it works in OpenAI.'
        nr = transport.normalize_response(_resp(text))
        assert nr.finish_reason == "stop"
        assert nr.tool_calls is None
        assert nr.content == text

    def test_envelope_with_extra_keys_not_recovered(self, transport):
        # Arbitrary JSON that merely contains tool_calls is not the message envelope.
        env = json.dumps({"tool_calls": [{"name": "f", "arguments": {}}], "example": True, "note": "docs"})
        nr = transport.normalize_response(_resp(env))
        assert nr.finish_reason == "stop"
        assert nr.tool_calls is None

    def test_malformed_entry_not_recovered(self, transport):
        env = json.dumps({"content": "", "tool_calls": [{"arguments": {}}]})  # no name
        nr = transport.normalize_response(_resp(env))
        assert nr.finish_reason == "stop"
        assert nr.tool_calls is None

    def test_empty_tool_calls_list_not_recovered(self, transport):
        nr = transport.normalize_response(_resp(json.dumps({"content": "", "tool_calls": []})))
        assert nr.finish_reason == "stop"
        assert nr.tool_calls is None

    def test_non_json_text_untouched(self, transport):
        nr = transport.normalize_response(_resp("just a normal answer"))
        assert nr.finish_reason == "stop"
        assert nr.tool_calls is None
        assert nr.content == "just a normal answer"
