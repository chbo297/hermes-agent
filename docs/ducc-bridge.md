# Hermes through the official ducc CLI

This optional local bridge routes Hermes text inference and inline image inputs
through the installed company `ducc` executable. It does not implement OneAPI
HTTP requests, copy ducc credentials, forge source signatures, or change billing
identifiers. The official client remains responsible for authentication and
company-side routing. **Successful requests prove use of ducc, not the final
cost centre. A company billing record is still needed to verify accounting.**

## Architecture

Hermes → authenticated `127.0.0.1` chat-completions endpoint → `ducc -p` →
company service. `ducc --bare --tools "" --strict-mcp-config` disables its own
action tools and local customizations. Hermes sends its stable system prompt,
ordered conversation transcript and function definitions. ducc returns a JSON
schema-constrained response. The bridge translates requested functions into
Hermes tool calls; Hermes retains execution, permissions and tool results.

The bridge strips inherited LLM keys, endpoint overrides, custom headers and
messaging credentials before launching ducc. Authentication comes from ducc's
normal installed configuration and login. Requests are never routed to an
alternate provider by this bridge.

## Requirements and setup

- macOS or Linux (process-group termination uses POSIX).
- An installed, logged-in ducc supporting `--bare`, `--system-prompt-file`,
  `--input-format stream-json`, and `--json-schema`.
- Python 3.11 or newer; bridge itself uses only the standard library.
- Verify available model names with `ducc models`.

Create a private directory and an unpredictable local token in a mode-600 file.
Create a mode-600 JSON config, using actual absolute paths:

```json
{
  "command": "/absolute/path/to/ducc",
  "port": 17861,
  "token_file": "/absolute/private/directory/token",
  "timeout": 600,
  "heartbeat_seconds": 10,
  "max_concurrency": 3,
  "models": ["Opus 4.8", "Opus 5", "Claude Sonnet 5", "gpt-5.6-sol"]
}
```

Run `python scripts/ducc_bridge.py --config /absolute/path/config.json` under a
service manager. Bind address is deliberately fixed to `127.0.0.1`; both health
and model endpoints require the local token. `/health` only checks the bridge,
not ducc login, upstream availability or billing. Production requests use
`/v1/chat/completions`; `/v1/models` returns the configured allowlist.

Put the same token in the profile's `.env` as `DUCC_BRIDGE_API_KEY`. Configure
the existing Hermes named-provider surface, without changing agent core:

```yaml
model:
  provider: ducc
  default: Opus 4.8
providers:
  ducc:
    name: ducc
    base_url: http://127.0.0.1:17861/v1
    transport: chat_completions
    key_env: DUCC_BRIDGE_API_KEY
    models:
      Opus 4.8:
        context_length: 180000
        supports_vision: true
      Claude Sonnet 5:
        context_length: 180000
        supports_vision: true
fallback_providers: []
delegation:
  provider: ducc
  model: Opus 5
```

Pin every configured `auxiliary.<task>.provider` to `ducc` and set an allowed
model, including compression, vision, titles, session search and web extraction.
Use an auxiliary timeout at least as large as the bridge timeout. Change
`auxiliary.vision.fallback_chain` and any `fallback_providers` to ducc as well.
Audit scheduled-job overrides, session `/model` overrides, extra profiles and
skills/scripts with direct OneAPI calls separately. Old provider definitions
can be removed after checking those references. Restart the messaging gateway
so its existing clients do not retain the previous endpoint.

## Compatibility and limits

- This is a CLI transcript adapter, not a lossless Anthropic/OpenAI proxy.
  Historical roles and tool IDs are serialized as JSON inside a user message;
  native API role isolation is not identical. Prior transcript parts and the
  system prompt remain unchanged when another turn is appended.
- Every completion starts a fresh CLI process. Structured output can require
  additional internal inference turns. Startup, wrapper prompts and repeated
  context add latency and tokens. Cache hits are reported when ducc reports
  them, but equivalent caching efficiency to the direct API is **not** claimed.
  The installed model's input headroom should include this overhead.
- SSE is buffered compatibility output rather than token-by-token upstream
  streaming: the assistant answer still arrives after ducc finishes. But for
  `stream=true` the bridge sends the HTTP 200 and SSE headers immediately, emits
  a `role` primer chunk, and then an empty-delta keep-alive chunk every
  `heartbeat_seconds` (default 10, must be `< 30`) while ducc is still running,
  so a slow turn never presents a silent channel or triggers the consumer's
  "N s with no output yet" / auto-reconnect path. A streamed request that fails
  reports the error in-band as a `data: {"error": ...}` event (headers are
  already 200), matching OpenAI streaming; non-streamed requests keep their HTTP
  error codes. Set the bridge `timeout` high enough for large-context auxiliary
  calls (e.g. compression of a long transcript can take minutes). Usage includes
  reported input, cache creation, cache reads and output; estimated dollar
  amounts are intentionally omitted.
- Inline PNG, JPEG, GIF and WebP image data URLs are forwarded as actual image
  blocks. Remote image URLs, audio, video and binary documents are rejected,
  not silently discarded. A caller must download/convert images beforehand.
- `tool_choice` (`none`, `required`, named function) is supported. Tool names and
  JSON-object arguments are validated before returning calls. Argument schemas
  are instructions to ducc; Hermes remains responsible for tool validation.
- `response_format` is passed as an instruction for the content string. Only
  the outer response envelope is constrained by ducc's JSON Schema machinery.
- `reasoning_effort` maps to ducc's supported effort levels. Temperature,
  `max_tokens`, stop sequences, seed, logprobs and multiple completions are not
  equivalent API controls here; the CLI manages generation. Do not use this
  adapter where strict token caps or exact sampling semantics are required.
- Timeout or a disconnected caller terminates the process group. Requests above
  the concurrency limit return 429. CLI errors return sanitized 502/504 errors;
  credentials and prompt contents are not written to bridge logs. The official
  client may still maintain its own diagnostics under its normal configuration.
- Installation, login, account entitlement, model availability, client updates
  and accounting remain company-client responsibilities. Run a harmless
  `ducc -p` check directly when troubleshooting a sanitized bridge error.

## Validation and rollback

### 2026-09-11 large-transcript fix

The original bridge retried `Popen.communicate(None)` every 0.5 seconds after
starting `communicate(payload)`. If ducc had not read the whole payload before
the first timeout, POSIX Python stopped servicing stdin on subsequent calls.
Large skill outputs could therefore leave ducc waiting for the rest of its JSON
line until the bridge's 240-second timeout. Model fallback repeated the same
transport failure.

The bridge now passes a complete UTF-8 JSONL file as subprocess stdin, while
continuing to poll stdout/stderr for timeout and cancellation. Both input and
system prompt files are mode 600 in a private temporary directory, removed on
normal completion, timeout or cancellation. Forced termination of the bridge
itself can leave temporary files, as with its existing system-prompt file.
The regression test uses an input over 1 MB and delays CLI reading beyond the
polling interval. It fails with the old implementation and passes with this fix.

Run `scripts/run_tests.sh tests/scripts/test_ducc_bridge.py -q` for real local
HTTP/subprocess tests, including Hermes provider resolution with a temporary
profile. No external model requests are made by that suite.

Before changing a live profile, save its config with mode 600, verify a real
tool roundtrip and image input, then run an actual Hermes agent against a
temporary test file. After switching, verify the resolved main, auxiliary and
fallback endpoints are all local. Confirm the first production requests in the
company's billing system; CLI success and `costUSD` cannot establish attribution.

To roll back, restore the saved profile config, restore any session provider
overrides that were migrated, restart Hermes, then stop/remove the bridge's
service. Existing OneAPI credentials do not need to be changed or rotated.
Do not restore the whole `.env` if unrelated credentials have since changed;
only remove the bridge's local token entry if no longer needed.
