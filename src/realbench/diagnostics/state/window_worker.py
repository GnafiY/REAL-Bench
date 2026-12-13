"""Run closed State windows asynchronously from the recorder's event buffer."""

from threading import Thread

from realbench.diagnostics.collect import StateEventReader
from realbench.diagnostics.intent.io import write_json
from realbench.diagnostics.model import DiagnosticJsonModel, RequestBudget
from realbench.diagnostics.state.capture import CAPTURE_VERSION
from realbench.diagnostics.state.models import DialogueEvent
from realbench.diagnostics.state.window_graph import (
    WindowGraphProjector,
    graph_model_config,
    state_windows,
)


class WindowGraphWorker:
    """Process ordered events directly from the recorder's buffer."""

    def __init__(self, task, recorder, config, directory, capabilities):
        self.recorder = recorder
        self.directory = directory
        self.reader = StateEventReader(recorder, config.state_sidecar_stability_seconds)
        self.budget = RequestBudget(None)
        model = DiagnosticJsonModel(
            graph_model_config(config),
            "state_interaction",
            directory / "requests",
            self.budget,
        )
        self.projector = WindowGraphProjector(
            task, recorder, model, capabilities, directory
        )
        self.committed_sequence = -1
        self.error = None
        self.thread = Thread(
            target=self._run, daemon=True, name="realbench-state-windows"
        )

    def start(self):
        self.thread.start()

    def _events(self):
        for sequence, (raw, _) in enumerate(self.reader):
            event = DialogueEvent.model_validate(raw)
            if event.sequence != sequence:
                raise ValueError("state_event_sequence_gap")
            yield event

    def _run(self):
        try:
            for window in state_windows(self._events()):
                self.projector.process(window)
                self.committed_sequence = window[-1].sequence
        except Exception as exc:
            self.error = type(exc).__name__
        finally:
            self.budget.close()

    def close_and_drain(self):
        self.reader.close()
        self.thread.join()
        failure = self.error
        if any(e.get("kind") == "state_dialogue_capture" for e in self.recorder.errors):
            failure = failure or "state_dialogue_capture_failed"
        result = self.projector.report(failure=failure)
        write_json(self.directory / "state_interaction.json", result)
        write_json(
            self.directory / "status.json",
            {
                "status": result["status"],
                "capture_version": CAPTURE_VERSION,
                "received_sequence": len(self.recorder.state_events) - 1,
                "committed_sequence": self.committed_sequence,
                "windows": result["evaluation_log"]["windows"],
            },
        )
        return result
