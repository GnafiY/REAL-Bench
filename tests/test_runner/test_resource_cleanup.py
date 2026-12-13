"""Startup/runner cleanup preserves the first fault and other resources."""

import json
from types import SimpleNamespace

import pytest

from realbench.data_model.tasks import Task, UserScenario
from realbench.orchestrator.modes import CommunicationMode
from realbench.orchestrator.orchestrator import BaseOrchestrator
from realbench.runner.build import user_tools_for_task
from realbench.runner.simulation import run_simulation
from realbench.utils.errors import ProviderRequestError, error_detail

TASK_ID = "0138_t6mwmx3ilpme496q17bhcx0f39vm1a9o"


def task(**kwargs):
    return Task(
        id=TASK_ID, user_scenario=UserScenario(instructions="Current request"), **kwargs
    )


def test_unexpected_tool_discovery_failure_is_not_silently_ignored():
    original = RuntimeError("Unexpected tool discovery failure")

    def fail(**kwargs):
        raise original

    with pytest.raises(RuntimeError) as caught:
        user_tools_for_task(
            SimpleNamespace(user_tools=object(), get_user_tools=fail), task()
        )
    assert caught.value is original
    assert user_tools_for_task(SimpleNamespace(user_tools=None), task()) is None
    with pytest.raises(ValueError, match="requests user tools"):
        user_tools_for_task(
            SimpleNamespace(user_tools=None),
            task(user_tools=["Contacts__get_contacts"]),
        )


@pytest.mark.parametrize("failure_at", ["initialize", "step"])
def test_orchestrator_failure_still_closes_runtime_environment_and_participants(
    failure_at,
):
    primary = ValueError("Original failure")
    secondary = OSError("Runtime close failure")
    calls = []

    def fail():
        raise primary

    def close_runtime():
        calls.append("runtime")
        raise secondary

    runtime = SimpleNamespace(
        started=False, advance=lambda *_: None, close=close_runtime
    )
    orchestrator = SimpleNamespace(
        environment=SimpleNamespace(
            scenario_runtime=runtime, close=lambda: calls.append("environment")
        ),
        _tool_executor=SimpleNamespace(close=lambda: calls.append("executor")),
        _cleanup=lambda: calls.append("participants"),
        initialize=fail if failure_at == "initialize" else lambda: None,
        _runtime_managers=lambda: [],
        step=fail,
        done=False,
        mode=CommunicationMode.FULL_DUPLEX,
    )
    runtime.time = lambda: 0
    with pytest.raises(ValueError) as caught:
        BaseOrchestrator.run(orchestrator)
    assert caught.value is primary
    assert calls == ["runtime", "executor", "environment", "participants"]
    assert error_detail(primary)["cleanup_errors"][0]["phase"] == "scenario_runtime"


def test_runner_drain_failure_does_not_skip_recorder_or_active_finalize(
    monkeypatch, tmp_path
):
    primary = ValueError("Original simulation fault")
    calls = []

    class Recorder:
        def __init__(self, *args):
            pass

        def set_state_event_sink(self, sink):
            pass

        def close(self):
            calls.append("recorder")

    class Sidecar:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            pass

        def submit(self, event):
            pass

        def close_and_drain(self):
            calls.append("sidecar")
            raise OSError("Secondary drain fault")

    class Manager:
        def __init__(self, *args, **kwargs):
            pass

        def install(self):
            pass

        def finalize(self, *args):
            calls.append("active")

    def fail():
        raise primary

    orchestrator = SimpleNamespace(
        task=task(),
        call_context=None,
        run=fail,
        agent=SimpleNamespace(),
        user=SimpleNamespace(),
        termination_reason=None,
        environment=SimpleNamespace(
            get_domain_name=lambda: "gaia2",
            tools=SimpleNamespace(tools={}),
            scenario_runtime=SimpleNamespace(time=lambda: 0),
        ),
    )
    monkeypatch.setattr("realbench.diagnostics.collect.EvidenceRecorder", Recorder)
    monkeypatch.setattr(
        "realbench.diagnostics.state.sidecar.StateShadowWorker", Sidecar
    )
    monkeypatch.setattr("realbench.metrics.active.manager.ActiveMetricManager", Manager)
    with pytest.raises(ValueError) as caught:
        run_simulation(
            orchestrator,
            diagnostics_dir=tmp_path,
            metrics_config={
                "measures": ["state_interaction"],
                "state_management": "event",
                "state_sidecar": "online_full",
            },
            active_metrics_config={},
        )
    assert caught.value is primary
    assert calls == ["sidecar", "recorder", "active"]
    assert error_detail(primary)["cleanup_errors"][0]["phase"] == "state_sidecar"


def test_hotword_preflight_keeps_cause_when_environment_cleanup_also_fails(monkeypatch):
    from realbench.runner.build import _playback_hotwords
    from realbench.utils.errors import cleanup_steps

    original = FileNotFoundError("Missing offline hotword input")

    def materials(_):
        raise original

    environment = SimpleNamespace(get_user_asr_materials=materials)

    def close():
        raise OSError("Secondary environment close failure")

    environment.close = close
    monkeypatch.setattr(
        "realbench.runner.build.build_environment", lambda *args, **kwargs: environment
    )
    config = SimpleNamespace(
        domain="gaia2",
        llm_user="unused",
        llm_args_user={},
        audio_native_config=SimpleNamespace(
            user_simulation=None,
            played_audio_asr=SimpleNamespace(
                asr_hotwords=SimpleNamespace(enabled=True, mode="user_background")
            ),
        ),
    )
    with pytest.raises(ProviderRequestError) as caught:
        try:
            _playback_hotwords(
                config, environment, task(), SimpleNamespace(language="en"), None
            )
        except Exception as error:
            cleanup_steps([("environment_setup", environment.close)], primary=error)
            raise
    assert caught.value.__cause__ is original
    detail = error_detail(caught.value)
    assert detail["operation"] == "asr_hotword_preparation"
    assert detail["cause_type"] == "FileNotFoundError"
    assert detail["cleanup_errors"][0]["phase"] == "environment_setup"
    json.dumps(detail)
