"""Tests for the Codex adapter.

Stubs the Docker environment.  Verifies:
  - registry registration
  - credential resolution
  - command shape (sandbox flag, model flag, JSON output, auth dir env)
  - model fallback when the first --model fails
  - coop + git shared plumbing reused from agents._coop
"""

import json
from unittest.mock import patch as mock_patch

import pytest

from cooperbench.agents import AgentResult, get_runner, list_agents
from cooperbench.agents.codex.adapter import (
    PROACTIVE_DELEGATION_TEXT,
    _azure_config_toml,
    _parse_subagents,
    _parse_subagents_backend,
    _subagents_config_toml,
    resolve_azure_config,
    resolve_credentials,
    resolve_local_endpoint,
)


class _FakeEnv:
    """Same content-keyed fake env used by the Claude Code adapter tests."""

    def __init__(self, responses_seq):
        # responses_seq is a list of {key: response} dicts.  Each entry
        # represents one "codex invocation cycle" (codex exec + stream
        # read).  We keep separate cursors for the codex command and the
        # stream-read so the fallback test correctly serves the error
        # stream for attempt 1 and the success stream for attempt 2.
        self._seq = list(responses_seq)
        self._codex_idx = 0
        self._stream_idx = 0
        self.executed: list[str] = []
        self.cleaned = False

    def _bucket(self, cursor: int) -> dict:
        return self._seq[min(cursor, len(self._seq) - 1)]

    def execute(self, action, cwd: str = "", *, timeout: int | None = None):
        command = action.get("command", "")
        self.executed.append(command)

        if "codex exec" in command:
            bucket = self._bucket(self._codex_idx)
            self._codex_idx += 1
        elif "codex-stream.jsonl" in command:
            bucket = self._bucket(self._stream_idx)
            self._stream_idx += 1
        else:
            bucket = self._bucket(self._codex_idx)

        for key, value in bucket.items():
            if key in command:
                return value
        return {"output": "", "returncode": 0}

    def cleanup(self):
        self.cleaned = True


@pytest.fixture
def fake_env_factory():
    def _factory(responses):
        return _FakeEnv(responses if isinstance(responses, list) else [responses])

    return _factory


@pytest.fixture(autouse=True)
def _clear_azure_env(monkeypatch):
    """Keep non-Azure tests hermetic: clear Azure provider env vars so a
    dev machine that has them set doesn't flip tests onto the Azure path.
    Azure tests re-set them explicitly."""
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("CODEX_VERSION", raising=False)


def _stream(steps: int = 1, error: bool = False, message: str = "") -> str:
    lines = [json.dumps({"type": "thread.started", "thread_id": "t1"})]
    for _ in range(steps):
        lines.append(json.dumps({"type": "turn.started"}))
        lines.append(
            json.dumps(
                {
                    "type": "turn.completed",
                    "usage": {
                        "input_tokens": 100,
                        "output_tokens": 50,
                        "cached_input_tokens": 0,
                        "reasoning_output_tokens": 0,
                    },
                }
            )
        )
    if error:
        lines.append(json.dumps({"type": "error", "message": message or "boom"}))
    return "\n".join(lines)


class TestRegistration:
    def test_codex_is_registered(self):
        assert "codex" in list_agents()

    def test_get_runner_returns_instance(self):
        runner = get_runner("codex")
        assert runner is not None
        assert hasattr(runner, "run")


class TestResolveCredentials:
    def test_openai_api_key_from_env(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        creds = resolve_credentials()
        assert creds == {"OPENAI_API_KEY": "sk-test"}

    def test_empty_when_no_key(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        creds = resolve_credentials()
        assert creds == {}


class TestResolveAzureConfig:
    def test_returns_config_when_both_set(self, monkeypatch):
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", "az-key")
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://r.cognitiveservices.azure.com/openai/v1/")
        cfg = resolve_azure_config()
        assert cfg == {
            "api_key": "az-key",
            # trailing slash stripped (codex appends /responses)
            "endpoint": "https://r.cognitiveservices.azure.com/openai/v1",
        }

    def test_none_when_key_missing(self, monkeypatch):
        monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://r/openai/v1")
        assert resolve_azure_config() is None

    def test_none_when_endpoint_missing(self, monkeypatch):
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", "az-key")
        monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
        assert resolve_azure_config() is None


class TestAzureConfigToml:
    def test_fragment_shape(self):
        toml = _azure_config_toml("https://r/openai/v1")
        assert 'model_provider = "azure"' in toml
        assert "[model_providers.azure]" in toml
        assert 'base_url = "https://r/openai/v1"' in toml
        assert 'env_key = "AZURE_OPENAI_API_KEY"' in toml
        # codex 0.132 only supports the responses wire API
        assert 'wire_api = "responses"' in toml


class TestAdapterRun:
    def _responses(self, stream_text: str, patch_text: str = ""):
        return {
            "cb-setup.sh": {"output": "installed\n", "returncode": 0},
            "codex exec": {"output": "", "returncode": 0},
            "codex-stream.jsonl": {"output": stream_text, "returncode": 0},
            "patch.txt": {"output": patch_text, "returncode": 0},
        }

    def test_solo_success(self, fake_env_factory, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        env = fake_env_factory(self._responses(_stream(steps=3), "diff --git a/x b/x\n+hi\n"))

        with mock_patch(
            "cooperbench.agents.codex.adapter._build_environment",
            return_value=env,
        ):
            runner = get_runner("codex")
            result = runner.run(
                task="implement X",
                image="cooperbench/example:task1",
                model_name="gpt-5.5",
            )

        assert isinstance(result, AgentResult)
        assert result.status == "Submitted"
        assert result.steps == 3
        assert result.input_tokens == 300
        assert result.output_tokens == 150
        assert result.patch.startswith("diff --git")
        assert env.cleaned

    def test_invocation_uses_required_flags(self, fake_env_factory, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        env = fake_env_factory(self._responses(_stream(), ""))

        with mock_patch(
            "cooperbench.agents.codex.adapter._build_environment",
            return_value=env,
        ):
            get_runner("codex").run(
                task="t",
                image="cooperbench/example:task1",
                model_name="gpt-5.5",
            )

        codex_cmds = [c for c in env.executed if "codex exec" in c]
        assert len(codex_cmds) == 1
        cmd = codex_cmds[0]
        assert "--sandbox danger-full-access" in cmd
        assert "--skip-git-repo-check" in cmd
        assert "--json" in cmd
        assert "--model gpt-5.5" in cmd or "--model 'gpt-5.5'" in cmd
        # Prompt comes from file, not inlined.
        assert "cb-instruction.txt" in cmd

    def test_auth_file_written_in_container(self, fake_env_factory, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        env = fake_env_factory(self._responses(_stream(), ""))

        with mock_patch(
            "cooperbench.agents.codex.adapter._build_environment",
            return_value=env,
        ):
            get_runner("codex").run(
                task="t",
                image="cooperbench/example:task1",
                model_name="gpt-5.5",
            )

        # Auth heredoc must contain the key, written to /tmp/codex-home/auth.json
        # (so CODEX_HOME=/tmp/codex-home picks it up).
        joined = "\n".join(env.executed)
        assert "OPENAI_API_KEY" in joined
        assert "sk-test" in joined
        assert "auth.json" in joined

    def test_model_fallback_on_invalid_model_error(self, fake_env_factory, monkeypatch):
        """If --model gpt-5.5 errors with a model-not-found, retry without --model."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        first = self._responses(_stream(error=True, message="model 'gpt-5.5' does not exist"), "")
        second = self._responses(_stream(steps=2), "diff --git a/x b/x\n+ok\n")
        env = fake_env_factory([first, second])

        with mock_patch(
            "cooperbench.agents.codex.adapter._build_environment",
            return_value=env,
        ):
            result = get_runner("codex").run(
                task="t",
                image="cooperbench/example:task1",
                model_name="gpt-5.5",
            )

        codex_cmds = [c for c in env.executed if "codex exec" in c]
        assert len(codex_cmds) == 2  # original + fallback
        assert "--model gpt-5.5" in codex_cmds[0] or "--model 'gpt-5.5'" in codex_cmds[0]
        # Fallback omits --model entirely.
        assert "--model" not in codex_cmds[1]
        assert result.status == "Submitted"

    def test_no_fallback_on_non_model_error(self, fake_env_factory, monkeypatch):
        """Non-model errors (rate limit, etc) should not trigger a retry."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        responses = self._responses(_stream(error=True, message="rate limited"), "")
        env = fake_env_factory(responses)

        with mock_patch(
            "cooperbench.agents.codex.adapter._build_environment",
            return_value=env,
        ):
            result = get_runner("codex").run(
                task="t",
                image="cooperbench/example:task1",
                model_name="gpt-5.5",
            )

        codex_cmds = [c for c in env.executed if "codex exec" in c]
        assert len(codex_cmds) == 1  # no retry
        assert result.status == "Error"

    def test_missing_api_key_skips_run(self, fake_env_factory, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        env = fake_env_factory(self._responses(_stream(), ""))

        with mock_patch(
            "cooperbench.agents.codex.adapter._build_environment",
            return_value=env,
        ):
            result = get_runner("codex").run(
                task="t",
                image="cooperbench/example:task1",
                model_name="gpt-5.5",
            )

        # Adapter still runs install + invokes codex, but codex will fail.
        # Status should be Error and error message should mention auth.
        assert result.status == "Error"

    def _azure_responses(self, patch_text: str = "", last_message: str = "", codex_rc: int = 0):
        return {
            "cb-setup.sh": {"output": "installed\n", "returncode": 0},
            "codex exec": {"output": "human readable output\n", "returncode": codex_rc},
            "codex-stream.jsonl": {"output": "human readable output\n", "returncode": 0},
            "codex-last-message.txt": {"output": last_message, "returncode": 0},
            "patch.txt": {"output": patch_text, "returncode": 0},
        }

    def test_azure_run_uses_non_json_and_provider_config(self, fake_env_factory, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", "az-key")
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://r.cognitiveservices.azure.com/openai/v1")
        env = fake_env_factory(self._azure_responses("diff --git a/x b/x\n+hi\n", "done", codex_rc=0))

        with mock_patch(
            "cooperbench.agents.codex.adapter._build_environment",
            return_value=env,
        ):
            result = get_runner("codex").run(
                task="t",
                image="cooperbench/example:task1",
                model_name="gpt-5.5-hao",
            )

        codex_cmds = [c for c in env.executed if "codex exec" in c]
        assert len(codex_cmds) == 1
        cmd = codex_cmds[0]
        # Azure path must NOT use --json, and must capture the last message.
        assert "--json" not in cmd
        assert "--output-last-message" in cmd
        assert "--model gpt-5.5-hao" in cmd or "--model 'gpt-5.5-hao'" in cmd
        # Azure key exported into the codex command (provider env_key).
        assert "AZURE_OPENAI_API_KEY" in cmd
        joined = "\n".join(env.executed)
        # config.toml carries the azure provider; auth.json is NOT written.
        assert "model_providers.azure" in joined or 'model_provider = "azure"' in joined
        assert "auth.json" not in joined
        assert result.status == "Submitted"
        assert result.patch.startswith("diff --git")
        # No JSONL telemetry on the Azure path.
        assert result.input_tokens == 0
        assert result.steps == 0

    def test_azure_key_survives_coop_mode(self, fake_env_factory, monkeypatch):
        """Regression: the coop branch must not wipe the Azure key.

        The is_coop block originally *reassigned* coop_env = {...}, which
        dropped AZURE_OPENAI_API_KEY (added before it) and made codex fail
        provider auth in coop/team — coop+git scored 0/N on the full sweep.
        """
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", "az-key")
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://r/openai/v1")
        env = fake_env_factory(self._azure_responses("diff --git a/x b/x\n+hi\n", "done", codex_rc=0))

        with mock_patch(
            "cooperbench.agents.codex.adapter._build_environment",
            return_value=env,
        ):
            get_runner("codex").run(
                task="t",
                image="cooperbench/example:task1",
                model_name="gpt-5.5-hao",
                agents=["agent1", "agent2"],
                agent_id="agent1",
                comm_url="redis://localhost:6379#run:abc",
                messaging_enabled=True,
            )

        cmd = next(c for c in env.executed if "codex exec" in c)
        # Both the coop vars AND the Azure key must be exported.
        assert "COOP_REDIS_URL" in cmd
        assert "AZURE_OPENAI_API_KEY" in cmd

    def test_azure_error_status_on_nonzero_exit(self, fake_env_factory, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", "az-key")
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://r/openai/v1")
        env = fake_env_factory(self._azure_responses("", "", codex_rc=1))

        with mock_patch(
            "cooperbench.agents.codex.adapter._build_environment",
            return_value=env,
        ):
            result = get_runner("codex").run(
                task="t",
                image="cooperbench/example:task1",
                model_name="gpt-5.5-hao",
            )
        assert result.status == "Error"

    def test_coop_messaging_and_git_setup_wired(self, fake_env_factory, monkeypatch):
        """Coop + git uses the same shared plumbing as Claude Code."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        env = fake_env_factory(self._responses(_stream(steps=2), ""))

        with mock_patch(
            "cooperbench.agents.codex.adapter._build_environment",
            return_value=env,
        ):
            get_runner("codex").run(
                task="t",
                image="cooperbench/example:task1",
                model_name="gpt-5.5",
                agents=["agent1", "agent2"],
                agent_id="agent1",
                comm_url="redis://localhost:6379#run:abc",
                git_server_url="git://cooperbench-git:9418/abc/repo.git",
                git_enabled=True,
                messaging_enabled=True,
                config={"git_network": "cooperbench"},
            )

        joined = "\n".join(env.executed)
        # Coop env vars are exported when invoking codex.
        codex_cmds = [c for c in env.executed if "codex exec" in c]
        assert any("COOP_REDIS_URL=" in c for c in codex_cmds)
        assert any("host.docker.internal" in c for c in codex_cmds)
        # Git setup ran before codex.
        assert "git remote add team git://cooperbench-git:9418/abc/repo.git" in joined
        assert "git checkout -b agent1" in joined


class TestLocalEndpoint:
    """``--base-url`` points codex at a self-hosted Responses server."""

    def _responses(self, stream_text: str):
        return {
            "cb-setup.sh": {"output": "installed\n", "returncode": 0},
            "codex exec": {"output": "", "returncode": 0},
            "codex-stream.jsonl": {"output": stream_text, "returncode": 0},
            "sessions -name": {"output": "/opt/codex-home/sessions/2026/11/27/rollout-a.jsonl\n", "returncode": 0},
            "rollout-a.jsonl": {"output": '{"type":"session_meta"}\n', "returncode": 0},
            "patch.txt": {"output": "", "returncode": 0},
        }

    def _run(self, env, tmp_path, config=None):
        with (
            mock_patch("cooperbench.agents.codex.adapter._build_environment", return_value=env) as build,
            mock_patch("cooperbench.agents.codex.adapter._probe_context_window", return_value=262144),
        ):
            result = get_runner("codex").run(
                task="t",
                image="cooperbench/example:task1",
                model_name="Qwen/Qwen3.5-9B",
                config=config,
                log_dir=str(tmp_path),
            )
        return result, build

    def test_resolve_appends_v1_and_rewrites_localhost(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://localhost:8000/")
        local = resolve_local_endpoint()
        assert local["host_url"] == "http://localhost:8000/v1"
        assert local["container_url"] == "http://host.docker.internal:8000/v1"
        assert local["api_key"] == "sk-placeholder"

    def test_run_renders_provider_keeps_json_and_harvests(self, fake_env_factory, monkeypatch, tmp_path):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-real")
        monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:8000/v1")
        env = fake_env_factory(self._responses(_stream(steps=2)))
        result, build = self._run(env, tmp_path)

        joined = "\n".join(env.executed)
        assert 'model_provider = "local"' in joined
        assert 'base_url = "http://host.docker.internal:8000/v1"' in joined
        assert "model_context_window = 262144" in joined
        assert "[agents]\nenabled = false" in joined
        assert "auth.json" not in joined
        assert "CODEX_VERSION=0.157.1 bash" in joined
        cmd = next(c for c in env.executed if "codex exec" in c)
        assert "--json" in cmd
        assert "--model Qwen/Qwen3.5-9B" in cmd
        assert "LOCAL_MODEL_API_KEY=sk-placeholder" in cmd
        assert "sk-real" not in joined
        assert "--add-host=host.docker.internal:host-gateway" in build.call_args.kwargs["extra_run_args"]
        assert result.status == "Submitted"
        assert (tmp_path / "agent_sessions" / "rollout-a.jsonl").read_text().startswith('{"type":"session_meta"}')

    def test_subagents_and_timeout_from_config(self, fake_env_factory, monkeypatch, tmp_path):
        monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://localhost:8000")
        env = fake_env_factory(self._responses(_stream(steps=1)))
        self._run(env, tmp_path, config={"subagents": 3, "codex_timeout": 1500, "codex_version": "0.158.0"})

        joined = "\n".join(env.executed)
        assert "[agents]\nenabled = true\nmax_concurrent_threads_per_session = 3" in joined
        assert "[features.multi_agent_v2]" in joined
        assert "CODEX_VERSION=0.158.0 bash" in joined
        assert "timeout -k 30 1500 codex exec" in next(c for c in env.executed if "codex exec" in c)

    def test_parse_subagents(self):
        assert _parse_subagents(False) == (False, 0)
        assert _parse_subagents("off") == (False, 0)
        assert _parse_subagents("on") == (True, 0)
        assert _parse_subagents(4) == (True, 4)
        assert _parse_subagents("2") == (True, 2)
        assert _parse_subagents(0) == (False, 0)

    def test_subagents_v1_backend_from_config(self, fake_env_factory, monkeypatch, tmp_path):
        monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://localhost:8000")
        env = fake_env_factory(self._responses(_stream(steps=1)))
        self._run(env, tmp_path, config={"subagents": 3, "subagents_backend": "v1"})

        joined = "\n".join(env.executed)
        assert "[agents]\nenabled = true\nmax_concurrent_threads_per_session = 3" in joined
        assert "[features]\nmulti_agent = true\nmulti_agent_v2 = false" in joined
        assert "[features.multi_agent_v2]" not in joined
        assert "multi_agent_mode_hint_text" not in joined

    def test_subagents_backend_rendering(self):
        assert _subagents_config_toml(True, 2) == _subagents_config_toml(True, 2, backend="v2")
        assert _subagents_config_toml(False, 0, backend="v1") == "[agents]\nenabled = false\n"
        assert _parse_subagents_backend(None) == "v2"
        assert _parse_subagents_backend("V1") == "v1"
        with pytest.raises(ValueError):
            _parse_subagents_backend("v3")

    def test_hint_text_is_one_toml_string(self):
        toml = _subagents_config_toml(True, 0)
        assert "max_concurrent_threads_per_session" not in toml
        assert json.dumps(PROACTIVE_DELEGATION_TEXT) in toml
