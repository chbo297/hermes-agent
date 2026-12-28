"""Real HTTP + subprocess coverage; no external inference or credentials."""
import copy
import json
import os
import sys
import threading
from pathlib import Path

import httpx
import pytest
from openai import OpenAI

from scripts.ducc_bridge import (
    BridgeError, BridgeServer, DuccRunner, child_env,
    completion_from_result, prepare_request,
)


def request(tools=False):
    body = {"model": "test-model", "messages": [{"role": "user", "content": "hello"}]}
    if tools:
        body["tools"] = [{"type": "function", "function": {
            "name": "lookup", "parameters": {"type": "object"}}}]
    return body


@pytest.fixture
def config(tmp_path):
    executable = tmp_path / "fake-ducc"
    executable.write_text(f"#!{sys.executable}\n" + '''
import json, sys
from pathlib import Path
args = sys.argv[1:]
assert args[args.index('--tools')+1] == ''
assert '--bare' in args and '--strict-mcp-config' in args
assert args[args.index('--output-format')+1] == 'stream-json'
assert 'Hermes' in Path(args[args.index('--system-prompt-file')+1]).read_text()
message = json.loads(sys.stdin.readline())
assert message['message']['role'] == 'user'
schema = json.loads(args[args.index('--json-schema')+1])
tool_schema = schema['properties']['tool_calls']
calls = []
if tool_schema.get('minItems'):
    calls = [{'name': tool_schema['items']['properties']['name']['enum'][0],
              'arguments': '{"value":42}'}]
print('Official updater banner')
print(json.dumps({'type':'system','subtype':'init'}))
print(json.dumps({'type':'result','subtype':'success','is_error':False,
 'structured_output':{'content':'ok','tool_calls':calls},
 'usage':{'input_tokens':10,'cache_read_input_tokens':5,'output_tokens':2}}))
''')
    executable.chmod(0o700)
    return {"command": str(executable), "models": ["test-model"], "timeout": 5}


@pytest.fixture
def server(config):
    server = BridgeServer(("127.0.0.1", 0), config, "test-local-token")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.runner.close()
    server.server_close()
    thread.join(5)


def test_official_cli_environment_excludes_provider_and_platform_secrets(monkeypatch):
    for name in ["ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_CUSTOM_HEADERS",
                 "BDLLM_API_KEY", "ONEAPI_API_KEY", "DUCC_BRIDGE_API_KEY", "INFOFLOW_APP_SECRET"]:
        monkeypatch.setenv(name, "must-not-leak")
    env = child_env()
    assert "must-not-leak" not in env.values()
    assert env.get("HOME") == os.environ.get("HOME")


def test_history_tool_ids_and_images_are_preserved_without_mutation():
    body = request(True)
    body["messages"] += [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_original",
         "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_original", "content": "found"},
        {"role": "user", "content": [{"type": "image_url", "image_url": {
            "url": "data:image/png;base64,aGVsbG8="}}]},
    ]
    original = copy.deepcopy(body)
    _, parts, _, _, _ = prepare_request(body)
    assert body == original
    assert json.loads(parts[1]["text"])["tool_calls"][0]["id"] == "call_original"
    assert json.loads(parts[2]["text"])["tool_call_id"] == "call_original"
    assert parts[-1]["source"]["data"] == "aGVsbG8="
    # Adding a turn cannot rewrite any part of the prior serialized prefix.
    body["messages"].append({"role": "user", "content": "next"})
    assert prepare_request(body)[1][:-1] == parts


def test_remote_images_fail_explicitly():
    body = request()
    body["messages"][0]["content"] = [{"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}]
    with pytest.raises(BridgeError, match="inline base64"):
        prepare_request(body)


def test_tool_choice_none_disables_calls():
    body = request(True)
    body["tool_choice"] = "none"
    _, _, schema, functions, _ = prepare_request(body)
    assert not functions
    assert schema["properties"]["tool_calls"]["maxItems"] == 0


@pytest.mark.parametrize("output", [
    {"content": "", "tool_calls": [{"name": "unknown", "arguments": "{}"}]},
    {"content": "", "tool_calls": [{"name": "lookup", "arguments": "[]"}]},
    {"content": "", "tool_calls": [{"name": "lookup", "arguments": "invalid"}]},
    {"content": "", "tool_calls": []},
])
def test_invalid_tool_output_never_executes(output):
    body = request(True)
    with pytest.raises(BridgeError):
        completion_from_result({"subtype": "success", "structured_output": output},
                               body, {"lookup": {}}, True)


def test_cli_failure_is_not_a_successful_assistant_message():
    with pytest.raises(BridgeError, match="no fallback"):
        completion_from_result({"subtype": "error", "is_error": True,
                                "result": "private credential error"}, request(), {}, False)


def test_http_auth_sdk_and_streaming_tool_calls(server):
    base = f"http://127.0.0.1:{server.server_port}"
    assert httpx.get(base + "/health", trust_env=False).status_code == 401
    with OpenAI(base_url=base + "/v1", api_key="test-local-token", max_retries=0) as client:
        assert client.models.list().data[0].id == "test-model"
        result = client.chat.completions.create(**request())
        assert result.choices[0].message.content == "ok"
        assert result.usage.prompt_tokens == 15
        assert result.usage.total_tokens == 17
        body = request(True)
        chunks = list(client.chat.completions.create(**body, tool_choice="required",
                      stream=True, stream_options={"include_usage": True}))
        # New streaming contract: an immediate role primer chunk keeps the channel
        # alive (so the consumer never prints "N s with no output yet"), followed by
        # optional empty-delta heartbeats, then the content/tool_calls chunk, a finish
        # chunk, and the usage chunk. Locate by content, not by fixed index, so the
        # assertions hold regardless of how many heartbeats were interleaved.
        assert chunks[0].choices[0].delta.role == "assistant"
        tool_chunks = [c for c in chunks
                       if c.choices and c.choices[0].delta and c.choices[0].delta.tool_calls]
        assert tool_chunks[0].choices[0].delta.tool_calls[0].function.name == "lookup"
        assert json.loads(tool_chunks[0].choices[0].delta.tool_calls[0].function.arguments) == {"value": 42}
        finish = [c for c in chunks if c.choices and c.choices[0].finish_reason]
        assert finish[0].choices[0].finish_reason == "tool_calls"
        usage_chunks = [c for c in chunks if c.usage]
        assert usage_chunks[0].usage.total_tokens == 17


def test_hermes_provider_resolution_uses_real_bridge(server, tmp_path, monkeypatch):
    import yaml
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("DUCC_BRIDGE_API_KEY", "test-local-token")
    base = f"http://127.0.0.1:{server.server_port}/v1"
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({
        "model": {"provider": "ducc-test", "default": "test-model"},
        "providers": {"ducc-test": {"name": "ducc-test", "base_url": base,
            "transport": "chat_completions", "key_env": "DUCC_BRIDGE_API_KEY",
            "models": {"test-model": {"context_length": 200000}}}}}))
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from agent.auxiliary_client import resolve_provider_client
    runtime = resolve_runtime_provider(requested="ducc-test")
    assert runtime["base_url"] == base
    assert runtime["api_mode"] == "chat_completions"
    client, model = resolve_provider_client("ducc-test", model="test-model")
    assert model == "test-model"
    assert client.chat.completions.create(**request()).choices[0].message.content == "ok"
    client.close()


def test_streaming_emits_heartbeats_while_ducc_is_slow(tmp_path):
    """The core fix: while ducc is still running, the bridge must emit periodic
    empty-delta keep-alive chunks so the consumer never sees a silent channel
    (the "N s with no output yet" / auto-reconnect symptom)."""
    executable = tmp_path / "slow-ducc"
    executable.write_text(f"#!{sys.executable}\n" + '''
import json, sys, time
time.sleep(1.5)
print(json.dumps({'type':'result','subtype':'success','is_error':False,
 'structured_output':{'content':'ok','tool_calls':[]},
 'usage':{'input_tokens':10,'output_tokens':2}}))
''')
    executable.chmod(0o700)
    config = {"command": str(executable), "models": ["test-model"],
              "timeout": 10, "heartbeat_seconds": 0.4}
    server = BridgeServer(("127.0.0.1", 0), config, "test-local-token")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        with httpx.stream("POST", base, trust_env=False, timeout=10,
                          headers={"Authorization": "Bearer test-local-token"},
                          json={**request(), "stream": True}) as resp:
            assert resp.status_code == 200  # headers arrive immediately, before ducc finishes
            lines = [l for l in resp.iter_lines() if l.startswith("data: ") and l != "data: [DONE]"]
        payloads = [json.loads(l[len("data: "):]) for l in lines]
        heartbeats = [p for p in payloads
                      if p.get("choices") and p["choices"][0].get("delta") == {}
                      and p["choices"][0].get("finish_reason") is None]
        assert heartbeats, "no keep-alive heartbeats emitted during the slow run"
        assert any(p.get("choices") and p["choices"][0].get("delta", {}).get("content") == "ok"
                   for p in payloads), "assistant content not streamed"
    finally:
        server.shutdown()
        server.server_close()



def test_timeout_terminates_cli_without_leaking_stderr(config, tmp_path):
    pid_file = tmp_path / "pid"
    Path(config["command"]).write_text(f"#!{sys.executable}\nimport os,time\n"
        f"open({str(pid_file)!r},'w').write(str(os.getpid()))\ntime.sleep(60)\n")
    config["timeout"] = 0.5
    runner = DuccRunner(config)
    with pytest.raises(BridgeError) as error:
        runner.complete(request())
    assert error.value.status == 504
    assert not runner.active
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)


def test_unknown_model_and_non_loopback_are_rejected(config):
    with pytest.raises(ValueError):
        BridgeServer(("0.0.0.0", 0), config, "token")
    with pytest.raises(BridgeError, match="allowlist"):
        DuccRunner(config).complete({**request(), "model": "other-billing-provider"})


def test_disconnected_caller_terminates_cli(config):
    runner = DuccRunner(config)
    with pytest.raises(BridgeError) as error:
        runner.complete(request(), disconnected=lambda: True)
    assert error.value.status == 499
    assert not runner.active


def test_concurrency_limit_does_not_launch_another_request(config):
    config["max_concurrency"] = 1
    runner = DuccRunner(config)
    assert runner.slots.acquire(blocking=False)
    try:
        with pytest.raises(BridgeError) as error:
            runner.complete(request())
        assert error.value.status == 429
        assert not runner.active
    finally:
        runner.slots.release()


def test_large_transcript_survives_slow_cli_startup(config):
    # A skill result can exceed pipe capacity before ducc finishes starting.
    # The complete JSON line and EOF must arrive even after a polling interval.
    script = Path(config['command'])
    script.write_text(script.read_text().replace(
        'message = json.loads(sys.stdin.readline())',
        'import time\ntime.sleep(0.8)\n'
        'message = json.loads(sys.stdin.readline())\n'
        'assert len(message["message"]["content"][0]["text"]) > 1_000_000\n'
        'assert sys.stdin.read() == ""'))
    config['timeout'] = 3
    body = request()
    body['messages'][0]['content'] = 'large skill output ' * 70000
    result = DuccRunner(config).complete(body)
    assert result['choices'][0]['message']['content'] == 'ok'
