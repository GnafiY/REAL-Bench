"""Lifecycle of an isolated, unmodified Qwen Gateway and native backend."""

import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

from realbench.adapters.qwen_audio_agent.config import QwenAgentConfig
from realbench.config import DEFAULT_QWEN_AGENT_PORT
from realbench.utils.errors import cleanup_steps


class DockerRuntime:
    """Own one container with mandatory inherited filesystem confinement."""

    def __init__(self, config: QwenAgentConfig):
        self.config = config
        self.container_id: str | None = None
        self.token = secrets.token_urlsafe(32)
        self.metadata: dict = {}
        self.diagnostics_path: Path | None = None
        self._redactions: list[str] = [self.token]
        # A timed-out Docker CLI can create a container before it writes the
        # cidfile. Keep a private label so that the launch can recover or clean
        # up that exact container without touching another evaluation.
        self.runtime_label = f"realbench-{uuid.uuid4().hex}"

    def _command(self, *args, env=None, missing_ok=False):
        result = subprocess.run(
            ["docker", *args],
            capture_output=True,
            text=True,
            timeout=self.config.boot_timeout_seconds,
            env=env,
        )
        # The platform wrapper can print an error while itself exiting zero.
        wrapper_failure = re.search(
            r"(?m)^Error: exit status [1-9][0-9]*\s*$",
            result.stdout + "\n" + result.stderr,
        )
        if result.returncode or wrapper_failure:
            if missing_ok and "No such container" in result.stdout + result.stderr:
                return ""
            # Docker stderr can include credential-bearing command arguments.
            reason = (
                "platform wrapper error"
                if wrapper_failure
                else f"exit {result.returncode}"
            )
            raise RuntimeError(f"Docker {args[0]} failed ({reason})")
        return result.stdout.strip()

    def start(self) -> str:
        """Start the fixed image and return its loopback control URL."""
        image = json.loads(self._command("image", "inspect", self.config.image))[0]
        labels = image.get("Config", {}).get("Labels") or {}
        supported_domains = labels.get(
            "org.realbench.qwen-agent.domains", "gaia2"
        ).split(",")
        if (getattr(self.config, "domain", None) or "gaia2") not in supported_domains:
            raise ValueError(
                "The configured Qwen image does not declare support for this domain; build the updated integration image"
            )
        if (
            labels.get("org.realbench.qwen-agent.protocol") != "1"
            or labels.get("org.realbench.qwen-agent.confinement")
            != "mount-namespace-v1"
        ):
            raise ValueError(
                "Build the Qwen Agent image with the supplied build script"
            )
        if (
            self.config.speech_to_speech
            and labels.get("org.realbench.speech-to-speech") != "1.1.0"
        ):
            raise ValueError(
                "Build the Speech-to-Speech 1.1.0 image for this configuration"
            )
        if (
            self.config.speech_to_speech
            and self.config.speech_to_speech.llm_fallback_api_key_env
            and labels.get("org.realbench.speech-llm-fallback") != "1"
        ):
            raise ValueError(
                "Build the frontend LLM fallback image for this configuration"
            )
        if (
            self.config.speech_to_speech
            and self.config.speech_to_speech.asr_model == "qwen-audio-3.1-asr-flash"
            and labels.get("org.realbench.speech-asr.qwen") != "1"
        ):
            raise ValueError("Build the Qwen frontend ASR image for this configuration")
        environment = dict(os.environ)
        args = [
            "run",
            "--detach",
            "--init",
            # These let the trusted launcher build a private filesystem/PID
            # view. It drops all capabilities and locks that view before exec.
            "--security-opt",
            "seccomp=unconfined",
            "--security-opt",
            "apparmor=unconfined",
            "--security-opt",
            "systempaths=unconfined",
            "--publish",
            f"127.0.0.1::{DEFAULT_QWEN_AGENT_PORT}",
            "--label",
            f"org.realbench.runtime={self.runtime_label}",
            "--env",
            "REALBENCH_BRIDGE_TOKEN",
        ]
        environment["REALBENCH_BRIDGE_TOKEN"] = self.token
        selected = self.config.resolved_environment()
        if self.config.speech_to_speech:
            selected["REALBENCH_S2S_BOOT_TIMEOUT_MS"] = str(
                round(self.config.boot_timeout_seconds * 1000)
            )
        for target, value in selected.items():
            environment[target] = value
            args.extend(["--env", target])
            if any(part in target for part in ("KEY", "TOKEN", "SECRET")):
                self._redactions.append(value)
        args.append(self.config.image)
        with tempfile.TemporaryDirectory(
            prefix="realbench-qwen-container-"
        ) as directory:
            cidfile = Path(directory) / "container-id"
            args[1:1] = ["--cidfile", str(cidfile)]
            try:
                container_id = self._command(*args, env=environment)
                if not re.fullmatch(r"[a-f0-9]{64}", container_id):
                    raise RuntimeError("Docker did not return a container ID")
                self.container_id = container_id
            except (TimeoutError, subprocess.TimeoutExpired):
                # Docker may have created the container even though the CLI
                # timed out before writing the cidfile. Recover that container
                # by its unique label; otherwise the next run would accumulate
                # orphaned bridges and eventually hit the same timeout.
                if cidfile.exists():
                    value = cidfile.read_text().strip()
                    if re.fullmatch(r"[a-f0-9]{64}", value):
                        self.container_id = value
                        cleanup_steps(
                            [("docker_startup", self.close)], primary=sys.exception()
                        )
                    raise
                matches = self._find_labeled_containers()
                if matches:
                    self.container_id = matches[0]
                    for extra in matches[1:]:
                        self._remove_container_quick(extra)
                else:
                    raise
            except BaseException:
                # A timed-out CLI can leave a successfully created container.
                # Its client-side cidfile identifies only this launch attempt.
                if cidfile.exists():
                    value = cidfile.read_text().strip()
                    if re.fullmatch(r"[a-f0-9]{64}", value):
                        self.container_id = value
                        cleanup_steps(
                            [("docker_startup", self.close)], primary=sys.exception()
                        )
                raise
        try:
            actual = json.loads(self._command("inspect", self.container_id))[0]
            host_config = actual.get("HostConfig", {})
            if (
                host_config.get("Privileged")
                or not {"seccomp=unconfined", "apparmor=unconfined"}.issubset(
                    host_config.get("SecurityOpt") or []
                )
                # Docker consumes systempaths=unconfined into these fields.
                or host_config.get("MaskedPaths") != []
                or host_config.get("ReadonlyPaths") != []
            ):
                raise RuntimeError(
                    "Private filesystem view requires the supported nonprivileged launch options"
                )
            # Shared HPC mounts are omitted from the private filesystem view.
            # Do not let injected storage hide beneath an allowed image root.
            system_roots = (
                "/opt",
                "/usr",
                "/bin",
                "/sbin",
                "/lib",
                "/lib64",
                "/etc",
                "/proc",
                "/sys",
                "/dev",
            )
            system_files = {
                "/etc/passwd",
                "/etc/group",
                "/etc/shadow",
                "/etc/sudoers",
                "/etc/hosts",
                "/etc/hostname",
                "/etc/resolv.conf",
                "/etc/localtime",
                "/etc/timezone",
                "/usr/bin/vc",
            }
            for mount in actual.get("Mounts", []):
                destination = mount["Destination"].rstrip("/") or "/"
                if destination in system_files:
                    continue
                if destination == "/" or any(
                    destination == root or destination.startswith(root + "/")
                    for root in system_roots
                ):
                    raise RuntimeError(
                        "Injected storage overlaps a sandbox system root"
                    )
            binding = self._command(
                "port", self.container_id, f"{DEFAULT_QWEN_AGENT_PORT}/tcp"
            ).splitlines()[0]
            if not binding.startswith("127.0.0.1:"):
                raise RuntimeError("The Qwen bridge must be bound to loopback")
            self.metadata = {
                "image_id": image["Id"],
                "labels": labels,
                "platform_mount_count": len(actual.get("Mounts", [])),
                "setup_security_options": host_config["SecurityOpt"],
                "setup_system_paths_unmasked": True,
            }
            return f"ws://{binding}/control"
        except BaseException as error:
            cleanup_steps([("docker_startup", self.close)], primary=error)
            raise

    def _find_labeled_containers(self) -> list[str]:
        """Find containers belonging to this launch after a CLI timeout."""
        try:
            result = subprocess.run(
                [
                    "docker",
                    "ps",
                    "-aq",
                    "--filter",
                    f"label=org.realbench.runtime={self.runtime_label}",
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired):
            return []
        if result.returncode:
            return []
        return [
            value
            for value in result.stdout.split()
            if re.fullmatch(r"[a-f0-9]{64}", value)
        ]

    @staticmethod
    def _remove_container_quick(container_id: str) -> None:
        """Best-effort cleanup for duplicate containers from one timed-out launch."""
        try:
            subprocess.run(
                ["docker", "rm", "--force", container_id],
                capture_output=True,
                text=True,
                timeout=15,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass

    def close(self):
        """Kill the owned process tree, including pending native backend work."""
        if self.container_id is not None:
            try:
                if self.diagnostics_path:
                    # Logs precede removal; never persist native settings or keys.
                    result = subprocess.run(
                        ["docker", "logs", self.container_id],
                        capture_output=True,
                        text=True,
                        timeout=15,
                    )
                    content = result.stdout + result.stderr
                    content = self.redact(content)
                    self.diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
                    descriptor = os.open(
                        self.diagnostics_path,
                        os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
                        0o600,
                    )
                    os.fchmod(descriptor, 0o600)
                    with os.fdopen(descriptor, "w") as stream:
                        stream.write(content)
            finally:
                primary = sys.exception()

                def remove():
                    self._command("rm", "--force", self.container_id, missing_ok=True)
                    self.container_id = None

                cleanup_steps([("docker_remove", remove)], primary=primary)

    def check_running(self):
        """Report a failed isolation launcher before waiting out a socket timeout."""
        if self.container_id is None:
            raise RuntimeError("The private filesystem launcher is not running")
        state = json.loads(self._command("inspect", self.container_id))[0].get(
            "State", {}
        )
        if not state.get("Running"):
            raise RuntimeError(
                "The private filesystem launcher exited before the Agent was ready; "
                "inspect the private container log with --verbose-logs"
            )

    def redact(self, content: str) -> str:
        """Remove forwarded credentials from private diagnostics."""
        for secret in self._redactions:
            if secret:
                content = content.replace(secret, "[REDACTED]")
        return content


class LocalProcessRuntime:
    """Launch Qwen Audio Agent bridge directly as a local Node.js subprocess (no Docker).

    Intended for Track 1 controllable mock backend evaluation where no autonomous
    shell/file-writing backend agent is executed.
    """

    def __init__(self, config: QwenAgentConfig):
        self.config = config
        self.process: subprocess.Popen[str] | None = None
        self.token = secrets.token_urlsafe(32)
        self.metadata: dict = {}
        self.diagnostics_path: Path | None = None
        self._redactions: list[str] = [self.token]
        self._trial_dir: Path | None = None
        self._log_file = None
        self._log_path: Path | None = None

    @staticmethod
    def _allocate_loopback_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])

    @staticmethod
    def _resolve_repo_relative(raw: str) -> Path:
        candidate = Path(raw).expanduser()
        if candidate.is_absolute():
            return candidate.resolve()
        repo_root = Path(__file__).resolve().parents[4]
        return (repo_root / candidate).resolve()

    def start(self) -> str:
        """Start the local bridge subprocess and return its loopback control URL."""
        raw_root = self.config.qwen_root or os.environ.get("REALBENCH_QWEN_ROOT")
        if not raw_root:
            raise ValueError(
                "LocalProcessRuntime requires qwen_root in config or REALBENCH_QWEN_ROOT"
            )
        qwen_root = self._resolve_repo_relative(raw_root)
        if not (qwen_root / "server/src/app/gateway-application.mjs").is_file():
            raise ValueError(
                f"Invalid qwen_root (missing gateway-application.mjs): {qwen_root}"
            )

        raw_node = self.config.node_bin or os.environ.get("REALBENCH_NODE_BIN")
        if raw_node:
            node_bin = str(self._resolve_repo_relative(raw_node))
        else:
            node_bin = shutil.which("node") or "node"

        repo_root = Path(__file__).resolve().parents[4]
        bridge_dir = repo_root / "integrations/qwen_audio_agent"
        bridge_script = bridge_dir / "bridge.mjs"
        acp_mock_script = bridge_dir / "acp_mock_bridge.mjs"
        if not bridge_script.is_file():
            raise FileNotFoundError(f"Missing Qwen bridge script: {bridge_script}")

        trial = Path(tempfile.mkdtemp(prefix="realbench-qwen-local-"))
        self._trial_dir = trial
        for sub in (
            "workspace",
            "config",
            "tmp",
            "state",
            "data",
            "cache",
            "prompts",
            "qwen",
            "qwen-runtime",
            "home",
        ):
            (trial / sub).mkdir(parents=True, exist_ok=True)

        port = self._allocate_loopback_port()
        environment = dict(os.environ)
        node_dir = str(Path(node_bin).resolve().parent)
        environment["PATH"] = (
            f"{node_dir}{os.pathsep}{environment.get('PATH', '')}"
            if Path(node_bin).is_file()
            else environment.get("PATH", "")
        )
        environment.update(
            {
                "REALBENCH_LOCAL_RUNTIME": "1",
                "REALBENCH_BRIDGE_PORT": str(port),
                "REALBENCH_BRIDGE_TOKEN": self.token,
                "REALBENCH_TRIAL_ROOT": str(trial),
                "REALBENCH_QWEN_ROOT": str(qwen_root),
                "REALBENCH_ACP_MOCK_BRIDGE": str(acp_mock_script),
                "TMPDIR": str(trial / "tmp"),
                "TMP": str(trial / "tmp"),
                "TEMP": str(trial / "tmp"),
                "XDG_CONFIG_HOME": str(trial / "config"),
                "XDG_CACHE_HOME": str(trial / "cache"),
                "XDG_DATA_HOME": str(trial / "data"),
                "XDG_STATE_HOME": str(trial / "state"),
            }
        )
        selected = self.config.resolved_environment()
        for target, value in selected.items():
            environment[target] = value
            if any(part in target for part in ("KEY", "TOKEN", "SECRET")):
                self._redactions.append(value)

        self._log_path = trial / "bridge.log"
        self._log_file = self._log_path.open("w", encoding="utf-8")
        try:
            self.process = subprocess.Popen(
                [node_bin, str(bridge_script)],
                cwd=str(trial / "workspace"),
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=self._log_file,
                stderr=subprocess.STDOUT,
                text=True,
            )
        except BaseException as error:
            cleanup_steps([("local_startup", self.close)], primary=error)
            raise

        self.metadata = {
            "runtime": "local_process",
            "qwen_root": str(qwen_root),
            "node_bin": node_bin,
        }
        return f"ws://127.0.0.1:{port}/control"

    def check_running(self):
        """Report premature subprocess exit before waiting out a socket timeout."""
        if self.process is None:
            raise RuntimeError("Local Qwen bridge process is not running")
        code = self.process.poll()
        if code is not None:
            tail = ""
            if self._log_path and self._log_path.is_file():
                tail = self.redact(
                    self._log_path.read_text(encoding="utf-8", errors="replace")[-1000:]
                ).strip()
            detail = f": {tail}" if tail else ""
            raise RuntimeError(
                f"Local Qwen bridge exited early with code {code}{detail}"
            )

    def close(self):
        """Stop the local bridge subprocess, persist redacted logs, and clean temp dir."""
        primary = sys.exception()
        try:
            if self.process is not None:
                if self.process.poll() is None:
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait(timeout=5)
                self.process = None
        finally:
            if self._log_file is not None:
                try:
                    self._log_file.close()
                finally:
                    self._log_file = None
            if (
                self.diagnostics_path
                and self._log_path is not None
                and self._log_path.is_file()
            ):
                content = self.redact(
                    self._log_path.read_text(encoding="utf-8", errors="replace")
                )
                self.diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
                descriptor = os.open(
                    self.diagnostics_path,
                    os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
                    0o600,
                )
                os.fchmod(descriptor, 0o600)
                with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                    stream.write(content)
            if self._trial_dir is not None:
                shutil.rmtree(self._trial_dir, ignore_errors=True)
                self._trial_dir = None
                self._log_path = None
        if primary is not None:
            return

    def redact(self, content: str) -> str:
        """Remove forwarded credentials from private diagnostics."""
        for secret in self._redactions:
            if secret:
                content = content.replace(secret, "[REDACTED]")
        return content
