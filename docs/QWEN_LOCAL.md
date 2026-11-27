# Running CooperBench against a self-hosted Qwen (or any vLLM endpoint)

CooperBench's `claude_code` adapter wraps the official `claude-code` CLI,
which speaks Anthropic's `/v1/messages` API. vLLM v0.17.1+ implements
that same API natively — so claude-code can talk to a vLLM server
**directly, with no translation proxy in between**.

```
claude-code (Anthropic /v1/messages) ───► vLLM /v1/messages
```

## Prerequisites

- Docker (CooperBench runs each task in a container)
- Redis on `localhost:6379` for coop messaging:
  ```
  docker run -d --name cb-redis -p 6379:6379 redis:7-alpine
  ```
- A vLLM (v0.17.1+) endpoint serving your model with tool-calling
  enabled. Reference serve flags (Qwen3.5-9B at 128k):
  ```
  vllm serve Qwen/Qwen3.5-9B \
    --max-model-len 131072 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder
  ```

## Install

```bash
pip install cooperbench
```

That's it. No `litellm[proxy]`, no extras.

## Run

```bash
cooperbench run \
  --base-url https://your-vllm-host.example.com \
  --auth-token dummy \
  -m Qwen/Qwen3.5-9B \
  -a claude_code \
  --setting coop \
  -s lite -c 2 \
  --no-auto-eval
```

That's the whole flow. claude-code (inside the task container) issues
`POST /v1/messages` to your vLLM, and vLLM responds in Anthropic format
directly.

### What each flag does

- `--base-url` — vLLM endpoint. Bare host or host+`/v1`; claude-code
  appends `/v1/messages` itself. Auto-rewritten to
  `host.docker.internal` for container reachability when it's a local URL.
- `--auth-token` — placeholder for vLLM (no auth needed); claude-code
  requires *some* credential env var to start.
- `-m Qwen/Qwen3.5-9B` — model name sent to vLLM. Must match
  vLLM's `--served-model-name`. The substring `qwen` (case-insensitive)
  is also how the adapter's `_MODEL_PROFILES` picks the small-context
  profile (tighter Read/MCP budgets + stripped tool surface).
- `-a claude_code` — selects the Claude Code adapter.

## What the adapter does for you

When `--base-url` is set, `src/cooperbench/agents/claude_code/adapter.py`:

1. Forwards `ANTHROPIC_BASE_URL` / `ANTHROPIC_AUTH_TOKEN` into the task
   container, rewriting `localhost` / `127.0.0.1` →
   `host.docker.internal` so the container can reach a host-side endpoint.
2. Adds `--add-host=host.docker.internal:host-gateway` to make that
   rewrite resolve.
3. Preserves the model name verbatim (no provider-prefix strip — vLLM
   controls naming via `--served-model-name`).
4. Injects a placeholder auth token if `--base-url` is set without one
   (claude-code refuses to start without a credential env var).
5. Writes `~/.claude/settings.json` inside the container with
   `CLAUDE_CODE_ATTRIBUTION_HEADER=0` — that header otherwise busts the
   KV cache on vLLM/llama.cpp backends (~90% slowdown).
6. Looks up the model name (case-insensitive substring) in
   `_MODEL_PROFILES`. For `qwen`, applies:
   - `max_output_tokens=4096`
   - `file_read_max_tokens=4000`
   - `mcp_max_output_tokens=2000`
   - `disallowed_tools=SMALL_CONTEXT_DISALLOWED_TOOLS`

Real Anthropic runs (i.e. no `--base-url`) are unaffected by any of this.

## Adding another small-context model

Edit `_MODEL_PROFILES` in
`src/cooperbench/agents/claude_code/adapter.py`:

```python
_MODEL_PROFILES = {
    "qwen": {...},
    "llama": {
        "max_output_tokens": 4096,
        "file_read_max_tokens": 4000,
        "mcp_max_output_tokens": 2000,
        "disallowed_tools": SMALL_CONTEXT_DISALLOWED_TOOLS,
    },
}
```

The key matches as a case-insensitive substring against `-m`. Cut a
release after merging.

## Inspecting a run

```
logs/<run-name>/coop/<repo>/<task>/<features>/
├── agent1_traj.json          # parsed trajectory + status + cost
├── agent2_traj.json
├── agent{N}.patch            # diff each agent produced (N = feature_id)
├── agent1_stream.jsonl       # raw claude-code stream events
├── agent2_stream.jsonl
├── agent1_session.jsonl      # session JSONL (tool calls, messages)
├── agent2_session.jsonl
├── agent1_sent.jsonl         # per-agent coop messaging log
├── agent2_sent.jsonl
├── conversation.json         # combined inter-agent messages
└── result.json               # both agents' summary
```

The `*_session.jsonl` files are the most useful — one JSON line per
tool call, tool result, or assistant message.

## Codex CLI against a local Responses endpoint (`-a codex`)

The `codex` adapter can drive the OpenAI Codex CLI (pinned to 0.157.1)
against any server with streaming `/v1/responses` and tool calls, such as
vLLM started with `--enable-auto-tool-choice --tool-call-parser
qwen3_coder --reasoning-parser qwen3`. The same `--base-url` /
`--auth-token` flags select it; `/v1` is appended when missing.

The task container reaches the host through the Docker bridge gateway
(`host.docker.internal`, usually `172.17.0.1`), so the server or the SSH
tunnel in front of it must listen there. A listener on `127.0.0.1` only is
unreachable from containers. Bind to `172.17.0.1`, not `0.0.0.0`, to keep
an unauthenticated endpoint off the network:

```bash
# e.g. a tunnel to an engine on a cluster node
ssh -N -L 172.17.0.1:18000:<engine-node>:8000 <login-host>
```

Per-run options go in an `--agent-config` YAML file:

| Key | Values | Default |
| --- | --- | --- |
| `subagents` | `off`, `on`, or N (on, at most N concurrent children) | `off` on this path |
| `subagents_backend` | `v2` (multi-agent V2) or `v1` (the older backend) | `v2` |
| `model_context_window` | tokens | `max_model_len` from the server's `/v1/models` |
| `codex_timeout` | seconds before codex is stopped | 7200 (no in-container stop) |
| `codex_version` | npm version of `@openai/codex` | `0.157.1`, or host `CODEX_VERSION` |
| `instruction_suffix` | text appended to the task prompt | none |

### Solo, sub-agents off

```bash
printf 'subagents: off\ncodex_timeout: 1800\n' > codex-off.yaml
cooperbench run -n qwen-codex-solo -a codex -m qwen38-27b-fp8 \
  --base-url http://172.17.0.1:18000 --agent-config codex-off.yaml \
  --setting solo -s flash -r samuelcolvin_dirty_equals_task -t 43 -f 2,3
```

### Solo, sub-agents on

```bash
printf 'subagents: 4\ncodex_timeout: 1800\n' > codex-sub.yaml
cooperbench run -n qwen-codex-solo-sub -a codex -m qwen38-27b-fp8 \
  --base-url http://172.17.0.1:18000 --agent-config codex-sub.yaml \
  --setting solo -s flash -r samuelcolvin_dirty_equals_task -t 43 -f 2,3
```

vLLM rejects the `agent_message` input item Codex uses to hand a child
its task and to return its result, so sub-agent runs on the default V2
backend go through a small rewriting proxy that turns those items into
user messages:

```bash
python3 scripts/agentmsg_proxy.py --listen 172.17.0.1:18001 \
  --upstream http://172.17.0.1:18000 &
# then use --base-url http://172.17.0.1:18001
```

`subagents_backend: v1` selects Codex's older sub-agent backend, which
sends no `agent_message` items (checked against a stub server, not yet
against vLLM): the child gets its task as a user message, and the parent
gets the result in the `wait_agent` output plus a user message
`<subagent_notification>`. Its tools sit in a `multi_agent_v1` namespace
(`spawn_agent`, `wait_agent`, `send_input`, `close_agent`,
`resume_agent`). It has no delegation-mode hint, and its `spawn_agent`
description says not to spawn unless the user asks, so it is a different
condition from V2. Its cap of N counts children until `close_agent`,
whereas V2 unloads finished children itself.

A model may not delegate on its own. To direct it, add a suffix to the
task prompt and report it as its own condition:

```bash
cat > codex-sub-directed.yaml <<'YAML'
subagents: 4
codex_timeout: 1800
instruction_suffix: >-
  Implement each feature in its own sub-agent, running in parallel, then
  integrate their work and check that both features work together.
YAML
```

### Coop

Redis must also be reachable from the containers. If `--redis` does not
answer, `cooperbench` starts its own Redis published on all interfaces,
so start one on the bridge first:

```bash
docker run -d --name cb-redis -p 172.17.0.1:6379:6379 redis:7-alpine
cooperbench run -n qwen-codex-coop -a codex -m qwen38-27b-fp8 \
  --base-url http://172.17.0.1:18000 --agent-config codex-off.yaml \
  --setting coop --redis redis://172.17.0.1:6379 \
  -s flash -r samuelcolvin_dirty_equals_task -t 43 -f 2,3
```

Score with `cooperbench eval -n <run name>` (or drop `--no-auto-eval`).

### What the adapter writes

`$CODEX_HOME/config.toml` (`CODEX_HOME=/opt/codex-home` in the container)
gets a `local` provider (`wire_api = "responses"`, placeholder key in
`LOCAL_MODEL_API_KEY`, excluded from agent commands), hosted web search,
login shells, analytics and the update check off, the context window, and
the sub-agent block. Sub-agents on renders what ARIES renders: `[agents]
enabled = true`, `max_concurrent_threads_per_session = N`, and
`[features.multi_agent_v2]` with Codex's proactive delegation hint;
`subagents_backend: v1` instead renders `[features] multi_agent = true`,
`multi_agent_v2 = false`. Off is `[agents] enabled = false`. `codex exec`
keeps `--json`.

### Logs

- `<agent>_stream.jsonl`: the parent's `codex exec --json` events. Its
  token usage covers the parent's own requests only, not its children.
- `<agent>_sessions/rollout-*.jsonl`: one Codex session record per thread,
  with every model input and tool call. A child's first line
  (`session_meta`) carries `parent_thread_id`, `thread_source:
  "subagent"` and `agent_path` (e.g. `/root/child1`; null under v1, where
  the turn metadata's `agent_name` is `/root` for children too); the
  parent's has neither. Children run in the same container and working tree.

### Sub-agent tool format

Codex sends the collaboration tools (`spawn_agent`, `wait_agent`,
`send_message`, ...) as one Responses tool of type `namespace`. The server
must present them to the model and return calls with `namespace:
"collaboration"` (`"multi_agent_v1"` under v1); vLLM does this by flattening names to
`collaboration__spawn_agent` and mapping calls back. A call returned as a
bare `spawn_agent` is rejected by Codex (`unsupported call:
spawn_agent` on stderr).
