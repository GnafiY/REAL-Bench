import argparse
import json
from pathlib import Path

from realbench.adapters.avartha_pipecat.config import AvarthaPipecatConfig
from realbench.adapters.qwen_audio_agent.config import QwenAgentConfig
from realbench.config import (
    DEFAULT_AGENT_IMPLEMENTATION,
    DEFAULT_API_CONFIG_DIR,
    DEFAULT_AUDIO_NATIVE_MODELS,
    DEFAULT_AUDIO_NATIVE_PROVIDER,
    DEFAULT_INTEGRATION_DURATION_SECONDS,
    DEFAULT_INTERRUPTION_CHECK_INTERVAL_SECONDS,
    DEFAULT_LLM_EVAL_USER_SIMULATOR,
    DEFAULT_LLM_LOG_MODE,
    DEFAULT_LLM_TEMPERATURE_AGENT,
    DEFAULT_LLM_TEMPERATURE_USER,
    DEFAULT_LLM_USER,
    DEFAULT_LOG_LEVEL,
    DEFAULT_MAX_CONCURRENCY,
    DEFAULT_MAX_ERRORS,
    DEFAULT_MAX_STEPS,
    DEFAULT_MAX_STEPS_SECONDS,
    DEFAULT_NUM_TRIALS,
    DEFAULT_OPENAI_LIVE_BACKEND_MODEL,
    DEFAULT_PCM_SAMPLE_RATE,
    DEFAULT_RETRY_ATTEMPTS,
    DEFAULT_RETRY_MIN_WAIT,
    DEFAULT_SEED,
    DEFAULT_SILENCE_ANNOTATION_THRESHOLD_SECONDS,
    DEFAULT_TICK_DURATION_SECONDS,
    DEFAULT_USER_IMPLEMENTATION,
    DEFAULT_WAIT_TO_RESPOND_THRESHOLD_OTHER_SECONDS,
    DEFAULT_WAIT_TO_RESPOND_THRESHOLD_SELF_SECONDS,
)
from realbench.data_model.cascaded import CascadedConfigRequest
from realbench.data_model.live_config import LiveConfig
from realbench.data_model.persona import PersonaConfig
from realbench.data_model.run_config import AudioNativeConfig
from realbench.data_model.simulation import TextRunConfig, VoiceRunConfig
from realbench.runner import get_options, run_domain
from realbench.runner.work import parse_provider_limits


def _parse_live_config(value: str) -> LiveConfig:
    """Read a JSON object supplied inline or in a file."""
    try:
        if not value.lstrip().startswith("{"):
            value = Path(value).read_text()
        return LiveConfig.model_validate_json(value)
    except (OSError, ValueError) as error:
        raise argparse.ArgumentTypeError(
            f"Invalid Live configuration: {error}"
        ) from error


def add_run_args(parser):
    parser.add_argument(
        "--played-audio-asr-config",
        type=Path,
        help="JSON overrides for evaluation-side playback transcription.",
    )
    """Add run arguments to a parser."""
    from realbench.evaluator.semantic_communication_cli import (
        add_communication_run_args,
    )
    from realbench.runner.cli import add_benchmark_run_args

    add_communication_run_args(parser)
    add_benchmark_run_args(parser)
    parser.add_argument(
        "--evaluation-type",
        choices=("env", "all"),
        default="env",
        help="Gaia2 environment assertion scoring. The legacy all value is an alias.",
    )
    domains = get_options().domains
    parser.add_argument(
        "--domain",
        "-d",
        type=str,
        choices=domains,
        action="append",
        help="Domain filter; repeatable for released voice runs. Omit to run all released voice domains.",
    )
    parser.add_argument(
        "--num-trials",
        type=int,
        default=DEFAULT_NUM_TRIALS,
        help="The number of times each task is run. Default is 1.",
    )
    parser.add_argument(
        "--agent",
        type=str,
        default=DEFAULT_AGENT_IMPLEMENTATION,
        choices=get_options().agents,
        help=f"The agent implementation to use. Default is {DEFAULT_AGENT_IMPLEMENTATION}.",
    )
    parser.add_argument(
        "--agent-llm",
        type=str,
        default=None,
        help="Historical model override; the default Agent connection comes from config/qw.env.",
    )
    parser.add_argument(
        "--agent-llm-args",
        type=json.loads,
        default=None,
        help=f"The arguments to pass to the LLM for the agent. Default is '{{\"temperature\": {DEFAULT_LLM_TEMPERATURE_AGENT}}}'.",
    )
    parser.add_argument(
        "--user",
        type=str,
        choices=get_options().users,
        default=DEFAULT_USER_IMPLEMENTATION,
        help=f"The user implementation to use. Default is {DEFAULT_USER_IMPLEMENTATION}.",
    )
    parser.add_argument(
        "--user-llm",
        type=str,
        default=None,
        help=f"The LLM to use for the user. Default is {DEFAULT_LLM_USER}.",
    )
    parser.add_argument(
        "--user-llm-args",
        type=json.loads,
        default=None,
        help=f"The arguments to pass to the LLM for the user. Default is '{{\"temperature\": {DEFAULT_LLM_TEMPERATURE_USER}}}'.",
    )
    parser.add_argument(
        "--task-set-name",
        type=str,
        default=None,
        choices=get_options().task_sets,
        help="The task set to run the simulation on. If not provided, will load default task set for the domain.",
    )
    parser.add_argument(
        "--task-split-name",
        type=str,
        default="base",
        help="The task split to run the simulation on. If not provided, will load 'base' split.",
    )
    parser.add_argument(
        "--task-ids",
        type=str,
        nargs="+",
        help="Explicit task IDs. Released voice runs accept canonical IDs from exactly one domain; custom/text runs use ordinary task IDs.",
    )
    parser.add_argument(
        "--num-tasks",
        type=int,
        default=None,
        help="Tasks per domain: released voice runs select from each frozen subset, consistently across languages; custom/text runs use ordinary task selection.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_MAX_STEPS,
        help=f"The maximum number of steps to run the simulation. Default is {DEFAULT_MAX_STEPS}.",
    )
    parser.add_argument(
        "--max-errors",
        type=int,
        default=DEFAULT_MAX_ERRORS,
        help=f"The maximum number of tool errors allowed in a row in the simulation. Default is {DEFAULT_MAX_ERRORS}.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Maximum wallclock time in seconds for each simulation. No timeout by default.",
    )
    parser.add_argument(
        "--save-to",
        "--output",
        type=str,
        required=False,
        help="The path to save the simulation results. Relative paths are saved under data/results/<save_to>/results.json. If not provided, a timestamped run name is used. If the file already exists, it will try to resume the run.",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=DEFAULT_MAX_CONCURRENCY,
        help=f"The maximum number of concurrent simulations to run. Default is {DEFAULT_MAX_CONCURRENCY}. "
        "With --workers, this is the number of simulations each worker process holds.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of worker processes to spawn. Omitted or 0 runs custom runs in "
        "this process; released benchmarks default to one worker and override 0 to one. "
        "N > 0 makes this process a controller that schedules and checkpoints "
        "while N worker processes execute (N x --max-concurrency simulations in flight); "
        "use when scaling beyond the single-process concurrency ceiling.",
    )
    parser.add_argument(
        "--provider-limit",
        type=str,
        default=None,
        help='Per-provider concurrency caps in controller mode, e.g. "openai=40,xai=20". '
        "Requires --workers.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"The seed to use for the simulation. Default is {DEFAULT_SEED}.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default=DEFAULT_LOG_LEVEL,
        help=f"The log level to use for the simulation. Default is {DEFAULT_LOG_LEVEL}.",
    )
    parser.add_argument(
        "--judge-from-user-llm",
        action="store_true",
        help="Shared API mode: use USER for judges only",
    )
    parser.add_argument(
        "--api-config-dir",
        type=Path,
        default=Path(DEFAULT_API_CONFIG_DIR),
        help="Directory containing config.env, qw.env and realbench.env (default: repository config/).",
    )
    parser.add_argument(
        "--metrics-config",
        type=Path,
        default=None,
        help="Independent diagnostic YAML profile",
    )
    parser.add_argument(
        "--active-metrics-config",
        type=Path,
        default=None,
        help="Active metric YAML profile",
    )
    parser.add_argument(
        "--gaia2-allow-stale-runtime",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--verbose-logs",
        action="store_true",
        default=False,
        help="Enable verbose logging: saves LLM call logs, audio files, per-task logs, and ticks (for audio-native). "
        "Files are saved to the save directory (auto-generated if --save-to not specified).",
    )
    parser.add_argument(
        "--audio-debug",
        action="store_true",
        default=False,
        help="Enable audio debugging for audio-native mode. Saves per-tick audio files and timing "
        "analysis report for diagnosing alignment issues. Requires --audio-native.",
    )
    parser.add_argument(
        "--audio-taps",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable audio tap recording for audio-native mode. Saves WAV files at each pipeline "
        "stage (pre-effects, post-noise, final, agent-input) for diagnosing "
        "signal property differences. Requires --audio-native.",
    )
    parser.add_argument(
        "--llm-log-mode",
        type=str,
        choices=["all", "latest"],
        default=DEFAULT_LLM_LOG_MODE,
        help="LLM debug logging mode. Only takes effect when --verbose-logs is enabled. "
        "'all' saves every LLM call (can generate many files), "
        "'latest' keeps only the most recent call of each type (saves space). "
        f"Default is '{DEFAULT_LLM_LOG_MODE}'. Ignored if --verbose-logs is not specified.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=None,
        help=f"Maximum number of retries for failed tasks. Default is {DEFAULT_RETRY_ATTEMPTS}.",
    )
    parser.add_argument(
        "--retry-delay",
        type=float,
        default=DEFAULT_RETRY_MIN_WAIT,
        help=f"Delay in seconds between retries. Default is {DEFAULT_RETRY_MIN_WAIT}.",
    )
    parser.add_argument(
        "--enforce-communication-protocol",
        action="store_true",
        default=False,
        help="Enforce communication protocol rules (e.g., no mixed messages with text and tool calls). Default is False.",
    )
    parser.add_argument(
        "--user-persona",
        type=json.loads,
        default=None,
        help="User persona config as JSON dict. Supports explicit values or weighted probabilities. "
        'Examples: \'{"verbosity": "minimal"}\', '
        '\'{"verbosity": {"minimal": 0.8, "standard": 0.2}}\'. '
        "If not provided, uses default behavior (standard verbosity).",
    )

    # Audio-native mode arguments
    parser.add_argument(
        "--saasr-config", default=None, help="SAASR worker and scene JSON configuration"
    )
    parser.add_argument(
        "--audio-native",
        action="store_true",
        default=False,
        help="Enable audio-native mode using DiscreteTimeAudioNativeAgent with VoiceStreamingUserSimulator. "
        "This enables full-duplex voice simulation using audio native APIs.",
    )
    parser.add_argument(
        "--audio-native-provider",
        type=str,
        choices=[
            "openai",
            "openai_live",
            "xai",
            "nova",
            "qwen",
            "qwen_agent",
            "avartha_pipecat",
            "phonic",
            "livekit",
            "launa",
        ],
        default=DEFAULT_AUDIO_NATIVE_PROVIDER,
        help=f"Audio native API provider. Default is '{DEFAULT_AUDIO_NATIVE_PROVIDER}'.",
    )
    parser.add_argument(
        "--cascaded-config",
        type=str,
        default=None,
        help="Cascaded config preset name for livekit provider. "
        "Available presets: 'default', 'openai-thinking'. "
        "See realbench.data_model.cascaded for details.",
    )
    parser.add_argument(
        "--audio-native-model",
        type=str,
        default=None,
        help="Audio native model to use. If not specified, uses the default model for the selected provider. "
        "For avartha_pipecat, it is only a label, since --avartha-base-url "
        "selects the agent.",
    )
    parser.add_argument(
        "--user-simulation-config",
        type=Path,
        default=None,
        help="JSON caller, dynamic followup and watchdog configuration, independent of the tested Agent",
    )
    parser.add_argument(
        "--live-config",
        type=_parse_live_config,
        help=(
            f"JSON file or object for openai_live: backend_model (default {DEFAULT_OPENAI_LIVE_BACKEND_MODEL}), "
            "delegation_mode (default client), voice, and frontend/backend prompts."
        ),
    )
    parser.add_argument(
        "--qwen-agent-config",
        default=None,
        help="JSON configuration file for the complete qwen_agent system provider.",
    )
    parser.add_argument(
        "--avartha-base-url",
        default=None,
        help=(
            "URL of the hosted Avartha agent the avartha_pipecat provider calls, "
            "https://<host>/inference/serverless/pipecat/v1/public/<agent_id>. "
            "Required for that provider, which also needs the live extra and "
            "AVARTHA_API_KEY."
        ),
    )
    parser.add_argument(
        "--realtime-generation",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run user LLM/TTS generation without blocking audio ticks. "
        "Defaults to enabled for the SAASR caller renderer. "
        "Use --no-realtime-generation to disable.",
    )
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        choices=["minimal", "low", "medium", "high", "xhigh"],
        default=None,
        help="Reasoning effort for thinking models. Only applies to providers that support it (e.g. OpenAI).",
    )
    parser.add_argument(
        "--tick-duration",
        type=float,
        default=DEFAULT_TICK_DURATION_SECONDS,
        help=f"Tick duration in seconds for audio-native mode. Default is {DEFAULT_TICK_DURATION_SECONDS}.",
    )
    parser.add_argument(
        "--max-steps-seconds",
        type=int,
        default=None,
        help=f"Maximum conversation duration in seconds; 0 disables the limit. Default is {DEFAULT_MAX_STEPS_SECONDS}.",
    )
    # Audio-native: Sample rates
    parser.add_argument(
        "--pcm-sample-rate",
        type=int,
        default=DEFAULT_PCM_SAMPLE_RATE,
        help=f"User simulator PCM synthesis sample rate. Default is {DEFAULT_PCM_SAMPLE_RATE}.",
    )

    # Audio-native: Turn-taking thresholds
    parser.add_argument(
        "--wait-to-respond-other",
        type=float,
        default=DEFAULT_WAIT_TO_RESPOND_THRESHOLD_OTHER_SECONDS,
        help=f"Min time since OTHER (agent) spoke before user responds (seconds). Default is {DEFAULT_WAIT_TO_RESPOND_THRESHOLD_OTHER_SECONDS}.",
    )
    parser.add_argument(
        "--wait-to-respond-self",
        type=float,
        default=DEFAULT_WAIT_TO_RESPOND_THRESHOLD_SELF_SECONDS,
        help=f"Min time since SELF (user) spoke before responding (seconds). Default is {DEFAULT_WAIT_TO_RESPOND_THRESHOLD_SELF_SECONDS}.",
    )
    parser.add_argument(
        "--interruption-check-interval",
        type=float,
        default=DEFAULT_INTERRUPTION_CHECK_INTERVAL_SECONDS,
        help=f"Interval for checking interruptions (seconds). Default is {DEFAULT_INTERRUPTION_CHECK_INTERVAL_SECONDS}.",
    )
    parser.add_argument(
        "--integration-duration",
        type=float,
        default=DEFAULT_INTEGRATION_DURATION_SECONDS,
        help=f"Integration duration for linearization (seconds). Default is {DEFAULT_INTEGRATION_DURATION_SECONDS}.",
    )
    parser.add_argument(
        "--silence-annotation-threshold",
        type=float,
        default=DEFAULT_SILENCE_ANNOTATION_THRESHOLD_SECONDS,
        help=f"Silence threshold for adding annotations to conversation history (seconds). Default is {DEFAULT_SILENCE_ANNOTATION_THRESHOLD_SECONDS}.",
    )

    # Audio-native: Agent behavior flags
    # Prompt format
    prompt_format_group = parser.add_mutually_exclusive_group()
    prompt_format_group.add_argument(
        "--xml-prompt",
        action="store_true",
        default=False,
        help="Use XML tags in system prompt (overrides auto-detection).",
    )
    prompt_format_group.add_argument(
        "--no-xml-prompt",
        action="store_true",
        default=False,
        help="Use plain text system prompt without XML tags (overrides auto-detection).",
    )

    # Resume mode
    parser.add_argument(
        "--auto-resume",
        action="store_true",
        default=False,
        help="Automatically resume from existing save file without prompting (for non-interactive runs).",
    )

    # Auto-review mode
    parser.add_argument(
        "--auto-review",
        action="store_true",
        default=False,
        help="Automatically run LLM conversation review after each simulation.",
    )
    parser.add_argument(
        "--review-mode",
        type=str,
        choices=["full", "user"],
        default="full",
        help="Review mode when --auto-review is enabled: 'full' (agent+user errors, default) or 'user' (user simulator only).",
    )
    parser.add_argument(
        "--review-model",
        type=str,
        default=DEFAULT_LLM_EVAL_USER_SIMULATOR,
        help=f"LLM model to use for review calls. Default is {DEFAULT_LLM_EVAL_USER_SIMULATOR}.",
    )


def _get_version() -> str:
    from realbench.utils.utils import get_realbench_version

    return get_realbench_version()


def run_intro():
    """Display a rich intro page describing what REAL-Bench can do."""
    from rich import box
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    console = Console()
    version = _get_version()

    # ── Banner ──────────────────────────────────────────────────────────
    banner = Text(justify="center")
    banner.append("\n")
    banner.append("REAL-Bench", style="bold cyan")
    banner.append(f"  v{version}\n", style="dim")
    banner.append(
        "A simulation framework for evaluating\nconversational AI agents\n",
        style="italic",
    )
    console.print(
        Panel(
            banner,
            border_style="cyan",
            padding=(1, 4),
        )
    )

    # ── Modes ───────────────────────────────────────────────────────────
    modes_table = Table(
        title="Communication Modes",
        box=box.SIMPLE_HEAVY,
        title_style="bold magenta",
        show_edge=False,
        pad_edge=False,
        padding=(0, 2),
    )
    modes_table.add_column("Mode", style="bold", no_wrap=True)
    modes_table.add_column("Description")
    modes_table.add_row(
        "Half-duplex (text)",
        "Turn-based text conversations. Agent and user take turns exchanging messages.",
    )
    modes_table.add_row(
        "Full-duplex (voice)",
        "Real-time audio-native voice using streaming APIs (OpenAI, Qwen, xAI).",
    )
    console.print(modes_table)
    console.print()

    # ── Domains ─────────────────────────────────────────────────────────
    domain_table = Table(
        title="Domains",
        box=box.SIMPLE_HEAVY,
        title_style="bold magenta",
        show_edge=False,
        pad_edge=False,
        padding=(0, 2),
    )
    domain_table.add_column("Domain", style="bold", no_wrap=True)
    domain_table.add_column("Description")
    domain_table.add_row("gaia2", "Gaia2 multi-stage tasks and interaction variants")
    console.print(domain_table)
    console.print()

    # ── Commands ────────────────────────────────────────────────────────
    cmd_table = Table(
        title="Commands",
        box=box.SIMPLE_HEAVY,
        title_style="bold magenta",
        show_edge=False,
        pad_edge=False,
        padding=(0, 2),
    )
    cmd_table.add_column("Command", style="bold green", no_wrap=True)
    cmd_table.add_column("What it does")
    cmd_table.add_row("realbench run", "Run a benchmark evaluation against a domain")
    cmd_table.add_row("realbench view", "Browse and inspect simulation results")
    cmd_table.add_row(
        "realbench domain <name>", "Show detailed documentation for a domain"
    )
    cmd_table.add_row(
        "realbench review <path>", "Run LLM-based conversation review on results"
    )
    cmd_table.add_row(
        "realbench evaluate-trajs <paths>",
        "Re-evaluate trajectories and recompute rewards",
    )
    cmd_table.add_row(
        "realbench check-data", "Verify data directory is set up correctly"
    )
    cmd_table.add_row("realbench start", "Start the local REAL-Bench HTTP API")
    cmd_table.add_row("realbench intro", "Show this page")
    console.print(cmd_table)
    console.print()

    # ── Quick Start ─────────────────────────────────────────────────────
    from rich.syntax import Syntax

    quick_start = (
        "# 1. Verify your setup\n"
        "realbench check-data\n"
        "\n"
        "# 2. Run a text (half-duplex) evaluation\n"
        "realbench run --domain gaia2 --agent-llm gpt-4.1 --user-llm gpt-4.1 "
        "--num-trials 1 --num-tasks 5\n"
        "\n"
        "# 3. Run a voice (full-duplex) evaluation\n"
        "realbench run --domain gaia2 --audio-native --num-tasks 1 --verbose-logs\n"
        "\n"
        "# 4. Browse results\n"
        "realbench view\n"
        "\n"
    )
    console.print(
        Panel(
            Syntax(quick_start, "bash", theme="monokai", line_numbers=False),
            title="[bold yellow]Quick Start[/bold yellow]",
            border_style="yellow",
            padding=(1, 2),
        )
    )

    # ── Tip ─────────────────────────────────────────────────────────────
    console.print(
        "\n[dim]Tip: Run any command with [bold]--help[/bold] for detailed usage, "
        "e.g. [bold green]realbench run --help[/bold green][/dim]\n"
    )


def main():
    parser = argparse.ArgumentParser(description="REAL-Bench command line interface")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Saved-run diagnostics are registered by their owning package.
    from realbench.diagnostics.cli import add_metrics_args

    add_metrics_args(
        subparsers.add_parser("metrics", help="REAL-derived saved-run diagnostics")
    )

    from realbench.domains.gaia2.cli import add_gaia2_args

    add_gaia2_args(
        subparsers.add_parser("gaia2", help="Import and verify native Gaia2 task data")
    )

    from realbench.runner.cli import add_benchmarks_args

    add_benchmarks_args(
        subparsers.add_parser(
            "benchmarks", help="Released benchmark manifests and their pins"
        )
    )

    run_parser = subparsers.add_parser("run", help="Run a benchmark")
    add_run_args(run_parser)

    def run_command(args):
        from realbench.runner.cli import selected_benchmark

        args.benchmark = selected_benchmark(args) or "none"
        benchmark_mode = args.benchmark != "none"
        if args.user_simulation_config and not args.audio_native:
            run_parser.error("--user-simulation-config requires --audio-native")
        if args.played_audio_asr_config and not args.audio_native:
            run_parser.error("--played-audio-asr-config requires --audio-native")
        if args.audio_native_provider == "qwen_agent" and not args.audio_native:
            run_parser.error("qwen_agent requires --audio-native")
        if not benchmark_mode and (
            len(args.domain or []) > 1 or len(args.language or []) > 1
        ):
            raise ValueError(
                "Custom/text runs require one domain and at most one language"
            )
        if not benchmark_mode and args.global_limit is not None:
            raise ValueError("--global-limit applies to released benchmarks")
        if benchmark_mode:
            from realbench.runner.cli import check_benchmark_selection

            check_benchmark_selection(args)
        user_persona_config = None
        if args.user_persona:
            user_persona_config = PersonaConfig.from_dict(args.user_persona)  # noqa: F841

        if args.live_config is not None and (
            not args.audio_native or args.audio_native_provider != "openai_live"
        ):
            run_parser.error(
                "--live-config requires --audio-native-provider openai_live and --audio-native"
            )

        # Build audio-native config if enabled
        audio_native_config = None
        if not args.audio_native and args.saasr_config:
            run_parser.error("SAASR rendering requires --audio-native")
        if args.audio_native:
            from realbench.data_model.played_audio_asr import PlaybackASRConfig
            from realbench.data_model.saasr import SaasrConfig

            saasr_config = None
            if args.saasr_config:
                try:
                    saasr_config = SaasrConfig.from_file(args.saasr_config)
                except (OSError, ValueError) as error:
                    run_parser.error(f"Invalid SAASR configuration: {error}")
            if saasr_config is None and benchmark_mode and not args.dry_run:
                run_parser.error("Benchmark voice evaluation requires --saasr-config")
            # Resolve model based on provider if not specified
            audio_native_model = args.audio_native_model
            if audio_native_model is None:
                audio_native_model = DEFAULT_AUDIO_NATIVE_MODELS[
                    args.audio_native_provider
                ]

            avartha_config = None
            qwen_agent_config = None
            if args.audio_native_provider == "qwen_agent":
                if not args.qwen_agent_config:
                    run_parser.error("qwen_agent requires --qwen-agent-config")
                try:
                    qwen_value = json.loads(Path(args.qwen_agent_config).read_text())
                    if qwen_value.get("api_config_dir") in (None, "config"):
                        qwen_value["api_config_dir"] = str(args.api_config_dir)
                    qwen_agent_config = QwenAgentConfig.model_validate(qwen_value)
                except (OSError, ValueError) as exc:
                    run_parser.error(f"invalid Qwen Agent configuration: {exc}")
            elif args.qwen_agent_config:
                run_parser.error("--qwen-agent-config requires provider qwen_agent")
            if args.audio_native_provider == "avartha_pipecat":
                if not args.avartha_base_url:
                    run_parser.error(
                        "--avartha-base-url is required when "
                        "--audio-native-provider avartha_pipecat"
                    )
                try:
                    avartha_config = AvarthaPipecatConfig(
                        base_url=args.avartha_base_url
                    )
                except ValueError as exc:
                    run_parser.error(f"invalid Avartha configuration: {exc}")

            # Determine use_xml_prompt: defaults to False (plain text)
            use_xml_prompt = False
            if args.xml_prompt:
                use_xml_prompt = True

            user_simulation = None
            if args.user_simulation_config or args.api_config_dir:
                from realbench.data_model.user_simulation import UserSimulationConfig

                try:
                    caller_values = (
                        json.loads(Path(args.user_simulation_config).read_text())
                        if args.user_simulation_config
                        else {}
                    )
                    if isinstance(caller_values, dict) and caller_values.get(
                        "api_config_dir"
                    ) in (None, "config"):
                        caller_values["api_config_dir"] = str(args.api_config_dir)
                    user_simulation = UserSimulationConfig.model_validate(caller_values)
                except (OSError, ValueError) as exc:
                    run_parser.error(f"invalid user simulation configuration: {exc}")
            try:
                asr_overrides = (
                    json.loads(args.played_audio_asr_config.read_text())
                    if args.played_audio_asr_config
                    else {}
                )
                if not isinstance(asr_overrides, dict):
                    raise ValueError("Playback ASR overrides must be a JSON object")
                played_audio_asr = PlaybackASRConfig.from_api_config(
                    args.api_config_dir, asr_overrides
                )
            except (OSError, ValueError) as error:
                run_parser.error(f"Invalid playback ASR configuration: {error}")
            audio_native_config = AudioNativeConfig(
                played_audio_asr=played_audio_asr,
                saasr_config=saasr_config,
                # Provider
                provider=args.audio_native_provider,
                model=audio_native_model,
                avartha_config=avartha_config,
                qwen_agent_config=qwen_agent_config,
                live_config=args.live_config,
                user_simulation=user_simulation,
                cascaded_request=(
                    CascadedConfigRequest(preset=args.cascaded_config)
                    if args.cascaded_config is not None
                    else None
                ),
                reasoning_effort=args.reasoning_effort,
                **({"voice": args.voice} if args.voice is not None else {}),
                realtime_generation=args.realtime_generation,
                # Timing
                tick_duration_seconds=args.tick_duration,
                **(
                    {"max_steps_seconds": args.max_steps_seconds}
                    if args.max_steps_seconds is not None
                    else {}
                ),
                # Sample rates
                pcm_sample_rate=args.pcm_sample_rate,
                # Turn-taking thresholds
                wait_to_respond_threshold_other_seconds=args.wait_to_respond_other,
                wait_to_respond_threshold_self_seconds=args.wait_to_respond_self,
                interruption_check_interval_seconds=args.interruption_check_interval,
                integration_duration_seconds=args.integration_duration,
                silence_annotation_threshold_seconds=args.silence_annotation_threshold,
                # Agent behavior
                use_xml_prompt=use_xml_prompt,
            )

        # Set global LLM log mode (used by verbose logging)
        from realbench.utils.llm_utils import set_llm_log_mode

        set_llm_log_mode(args.llm_log_mode)

        # Shared config kwargs
        pack_extension = None
        metrics_config = None
        if getattr(args, "metrics_config", None):
            from realbench.diagnostics.config import MetricsConfig

            metrics_config = MetricsConfig.load(
                args.metrics_config, args.api_config_dir, args.judge_from_user_llm
            ).model_dump(mode="json")
        active_metrics = None
        if getattr(args, "active_metrics_config", None):
            from realbench.metrics.active.config import ActiveMetricsConfig

            active_metrics = ActiveMetricsConfig.load(
                args.active_metrics_config, args.api_config_dir
            ).model_dump(mode="json")
        shared_kwargs = dict(
            evaluation_type=args.evaluation_type,
            active_metrics=active_metrics,
            gaia2_allow_stale_runtime=args.gaia2_allow_stale_runtime,
            metrics_config=metrics_config,
            localize_db=args.localize_db,
            **(
                {}
                if benchmark_mode or not args.language
                else {"language": args.language[0]}
            ),
            pack_extension=pack_extension,
            task_set_name=args.task_set_name,
            task_split_name=args.task_split_name,
            task_ids=args.task_ids,
            num_tasks=args.num_tasks,
            num_trials=args.num_trials,
            max_errors=args.max_errors,
            timeout=args.timeout,
            save_to=args.save_to,
            max_concurrency=args.max_concurrency,
            workers=0 if benchmark_mode else (args.workers or 0),
            provider_limits=parse_provider_limits(args.provider_limit),
            seed=args.seed,
            log_level=args.log_level,
            verbose_logs=args.verbose_logs,
            **(
                {"max_retries": args.max_retries}
                if args.max_retries is not None
                else {}
            ),
            retry_delay=args.retry_delay,
            auto_resume=args.auto_resume,
            auto_review=args.auto_review,
            review_mode=args.review_mode,
            review_model=args.review_model,
        )

        if not benchmark_mode and args.domain:
            shared_kwargs["domain"] = args.domain[0]
        from realbench.evaluator.semantic_communication_cli import (
            communicate_scoring_from_args,
        )

        communicate_scoring = communicate_scoring_from_args(args)
        if args.api_config_dir is not None:
            if communicate_scoring is not None and not (
                communicate_scoring.judge and communicate_scoring.judge.api_role
            ):
                raise ValueError(
                    "api_config_dir conflicts with explicit communicate judge"
                )
            from realbench.data_model.semantic_communication import CommunicateScoring

            if communicate_scoring is None:
                communicate_scoring = CommunicateScoring.model_validate(
                    {
                        "judge": {
                            "api_role": "USER"
                            if args.judge_from_user_llm
                            else "REPLY_JUDGE",
                            "api_config_dir": str(args.api_config_dir),
                        }
                    }
                )
        if communicate_scoring is not None:
            shared_kwargs["communicate_scoring"] = communicate_scoring
        if args.api_config_dir is not None:
            from realbench.utils.api_config import get_api_configuration

            user_profile = get_api_configuration(str(args.api_config_dir)).text("USER")
            shared_kwargs["llm_user"] = user_profile.litellm_model
            shared_kwargs["llm_args_user"] = dict(
                user_profile.args, api_config_dir=str(args.api_config_dir)
            )
            if not args.audio_native:
                agent_profile = get_api_configuration(str(args.api_config_dir)).text(
                    "AGENT"
                )
                args.agent_llm = args.agent_llm or agent_profile.litellm_model
                args.agent_llm_args = args.agent_llm_args or dict(
                    agent_profile.args, api_config_dir=str(args.api_config_dir)
                )
            if args.user_llm is not None or args.user_llm_args is not None:
                raise ValueError(
                    "Shared API mode selects caller connections through realbench.env"
                )
        if args.user_llm is not None:
            shared_kwargs["llm_user"] = args.user_llm
        if args.user_llm_args is not None:
            shared_kwargs["llm_args_user"] = args.user_llm_args

        if audio_native_config is not None:
            config = VoiceRunConfig(
                **shared_kwargs,
                audio_native_config=audio_native_config,
                audio_debug=getattr(args, "audio_debug", False),
                **(
                    {"audio_taps": args.audio_taps}
                    if args.audio_taps is not None
                    else {}
                ),
            )
        else:
            config = TextRunConfig(
                **shared_kwargs,
                agent=args.agent,
                llm_agent=args.agent_llm,
                llm_args_agent=args.agent_llm_args,
                user=args.user,
                max_steps=args.max_steps,
                enforce_communication_protocol=args.enforce_communication_protocol,
            )

        if benchmark_mode:
            from realbench.runner.cli import run_benchmark

            return run_benchmark(args, config)
        if args.dry_run:
            config.validate()
            print(config.model_dump_json(indent=2))
            return config
        return run_domain(config)

    run_parser.set_defaults(func=run_command)

    # View command
    view_parser = subparsers.add_parser("view", help="View simulation results")
    view_parser.add_argument(
        "--dir",
        type=str,
        help="Directory containing simulation files, or a benchmark matrix root. Defaults to data/results.",
    )
    view_parser.add_argument(
        "--file",
        type=str,
        help="Path to a simulation results file, ordinary run directory, or benchmark matrix root",
    )
    view_parser.add_argument(
        "--only-show-failed",
        action="store_true",
        help="Only show failed tasks.",
    )
    view_parser.add_argument(
        "--only-show-all-failed",
        action="store_true",
        help="Only show tasks that failed in all trials.",
    )
    view_parser.add_argument(
        "--expanded-ticks",
        action="store_true",
        help="Show expanded tick view instead of consolidated (for full-duplex simulations).",
    )
    view_parser.add_argument(
        "--max-tool-result-chars",
        type=int,
        default=500,
        help="Truncate tool results (e.g. retrieved knowledge articles) to this many characters. Default: 500.",
    )
    view_parser.add_argument(
        "--full-tool-results",
        action="store_true",
        help="Show full tool results without truncation.",
    )
    view_parser.set_defaults(func=lambda args: run_view_simulations(args))

    # Domain command
    domain_parser = subparsers.add_parser("domain", help="Show domain documentation")
    domain_parser.add_argument(
        "domain",
        type=str,
        help="Name of the domain to show documentation for (currently 'gaia2')",
    )
    domain_parser.set_defaults(func=lambda args: run_show_domain(args))

    # Start command
    start_parser = subparsers.add_parser(
        "start", help="Start the local REAL-Bench HTTP API"
    )
    start_parser.set_defaults(func=lambda args: run_start_servers())

    # Worker command (executes simulations for a `realbench run --workers N` controller)
    worker_parser = subparsers.add_parser(
        "worker",
        help="Run a worker process that executes simulations for a realbench controller "
        "(see `realbench run --workers`).",
    )
    worker_parser.add_argument(
        "--controller",
        type=str,
        required=True,
        help="Controller base URL, e.g. http://127.0.0.1:8321",
    )
    worker_parser.add_argument(
        "--slots",
        type=int,
        default=10,
        help="Concurrent simulations this worker holds (default: 10).",
    )
    worker_parser.add_argument(
        "--worker-id",
        type=str,
        default=None,
        help="Worker identity in controller logs (default: hostname-pid).",
    )

    def worker_command(args):
        from realbench.runner.worker import run_worker_command

        return run_worker_command(
            controller=args.controller, slots=args.slots, worker_id=args.worker_id
        )

    worker_parser.set_defaults(func=worker_command)

    # Intro command
    intro_parser = subparsers.add_parser(
        "intro", help="Show an overview of REAL-Bench and available commands"
    )
    intro_parser.set_defaults(func=lambda args: run_intro())

    # Check data command
    check_data_parser = subparsers.add_parser(
        "check-data", help="Check if data directory is properly configured"
    )
    check_data_parser.set_defaults(func=lambda args: run_check_data())

    # Evaluate trajectories command
    evaluate_parser = subparsers.add_parser(
        "evaluate-trajs", help="Evaluate trajectories and update rewards"
    )
    evaluate_parser.add_argument(
        "paths",
        nargs="+",
        help="Paths to trajectory files, directories, or glob patterns",
    )
    evaluate_parser.add_argument(
        "-o",
        "--output-dir",
        help="Directory to save updated trajectory files with recomputed rewards. If not provided, only displays metrics.",
    )
    evaluate_parser.add_argument(
        "--fresh-tasks",
        action="store_true",
        help="Re-grade against the current task definitions from the data directory instead of the ones embedded in each results file.",
    )
    evaluate_parser.add_argument(
        "--recorded-data-root",
        type=Path,
        help="Archived Gaia2 data and language binding for strict historical rescoring",
    )
    evaluate_parser.add_argument(
        "--api-config-dir", type=Path, default=Path(DEFAULT_API_CONFIG_DIR)
    )
    evaluate_parser.add_argument(
        "--evaluation-type",
        choices=("env", "all"),
        help="Gaia2 whole-task scoring mode. Saved runs are re-graded with environment assertions.",
    )
    evaluate_parser.add_argument(
        "--judge-from-user-llm",
        action="store_true",
        help="Use the configured user model connection for judging.",
    )
    evaluate_parser.set_defaults(func=lambda args: run_evaluate_trajectories(args))

    # Review command - LLM-based conversation review
    review_parser = subparsers.add_parser(
        "review", help="Run LLM-based conversation review on simulation results"
    )
    review_parser.add_argument(
        "path",
        help="Path to a results.json file or a directory containing results.json files",
    )
    review_parser.add_argument(
        "-m",
        "--mode",
        type=str,
        choices=["full", "user"],
        default="full",
        help="Review mode: 'full' (agent+user, default) or 'user' (user simulator only)",
    )
    review_parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Output path for the reviewed results (only used for single file)",
    )
    review_parser.add_argument(
        "--interruption-enabled",
        action="store_true",
        help="Flag indicating that interruption was enabled for these simulations",
    )
    review_parser.add_argument(
        "--show-details",
        action="store_true",
        help="Show detailed review results for each simulation",
    )
    review_parser.add_argument(
        "-c",
        "--max-concurrency",
        type=int,
        default=32,
        help="Maximum number of concurrent reviews (default: 32)",
    )
    review_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit review to first N simulations",
    )
    review_parser.add_argument(
        "--task-ids",
        type=str,
        nargs="+",
        default=None,
        help="Only review simulations for these task IDs",
    )
    review_parser.add_argument(
        "--log-llm",
        action="store_true",
        help="Log LLM request/response for each review call",
    )
    review_parser.add_argument(
        "--review-model",
        type=str,
        default=DEFAULT_LLM_EVAL_USER_SIMULATOR,
        help=f"LLM model to use for review calls. Default is {DEFAULT_LLM_EVAL_USER_SIMULATOR}.",
    )
    review_parser.set_defaults(func=lambda args: run_review(args))

    # Convert results format command
    convert_parser = subparsers.add_parser(
        "convert-results",
        help="Convert simulation results between storage formats",
    )
    convert_parser.add_argument(
        "path",
        help="Path to results.json or results directory to convert",
    )
    convert_parser.add_argument(
        "--to",
        dest="target_format",
        choices=["json", "dir"],
        default=None,
        help="Target format: 'json' (monolithic) or 'dir' (directory with individual sim files). "
        "If omitted, converts to the opposite of the current format.",
    )
    convert_parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Skip creating a .bak backup of the original file",
    )
    convert_parser.set_defaults(func=lambda args: run_convert_results(args))

    args = parser.parse_args()
    if not hasattr(args, "func"):
        run_intro()
        return

    args.func(args)


def run_view_simulations(args):
    from realbench.scripts.view_simulations import main as view_main

    if args.full_tool_results or args.max_tool_result_chars <= 0:
        max_tool_result_length = None
    else:
        max_tool_result_length = args.max_tool_result_chars

    view_main(
        sim_file=args.file,
        only_show_failed=args.only_show_failed,
        only_show_all_failed=args.only_show_all_failed,
        sim_dir=args.dir,
        expanded_ticks=args.expanded_ticks,
        max_tool_result_length=max_tool_result_length,
    )


def run_show_domain(args):
    from realbench.scripts.show_domain_doc import main as domain_main

    domain_main(args.domain)


def run_start_servers():
    from realbench.api_service.simulation_service import main as start_main

    start_main()


def run_check_data():
    from realbench.scripts.check_data import main as check_data_main

    check_data_main()


def run_evaluate_trajectories(args):
    import sys

    from loguru import logger

    from realbench.evaluator.evaluator import EvaluationType
    from realbench.scripts.evaluate_trajectories import evaluate_trajectories

    logger.configure(handlers=[{"sink": sys.stderr, "level": "ERROR"}])

    evaluate_trajectories(
        args.paths,
        args.output_dir,
        evaluation_type=EvaluationType(args.evaluation_type)
        if args.evaluation_type
        else None,
        fresh_tasks=getattr(args, "fresh_tasks", False),
        recorded_data_root=getattr(args, "recorded_data_root", None),
        api_config_dir=getattr(args, "api_config_dir", None),
        judge_from_user_llm=getattr(args, "judge_from_user_llm", False),
    )


def run_review(args):
    """Run LLM-based conversation review."""
    import sys
    from pathlib import Path

    from loguru import logger
    from rich.console import Console

    from realbench.scripts.review_conversation import (
        ReviewMode,
        find_results_files,
        review,
    )

    logger.configure(handlers=[{"sink": sys.stderr, "level": "WARNING"}])

    # Find all results files
    input_path = Path(args.path)
    results_files = find_results_files(input_path)

    if not results_files:
        console = Console()
        console.print(f"[red]No results.json files found in: {args.path}[/red]")
        sys.exit(1)

    # Run review for each results file
    mode = ReviewMode.FULL if args.mode == "full" else ReviewMode.USER
    console = Console()

    if len(results_files) > 1:
        console.print(
            f"\n📁 Found {len(results_files)} results files to review:",
            style="bold blue",
        )
        for i, rf in enumerate(results_files, 1):
            console.print(f"  {i}. {rf.parent.name}/results.json")
        console.print()

    for i, results_file in enumerate(results_files):
        if len(results_files) > 1:
            console.print(
                f"\n{'=' * 60}\n[bold cyan]Processing ({i + 1}/{len(results_files)}): {results_file.parent.name}[/bold cyan]\n{'=' * 60}"
            )

        review(
            results_path=str(results_file),
            mode=mode,
            output_path=args.output if len(results_files) == 1 else None,
            interruption_enabled=args.interruption_enabled,
            show_details=args.show_details,
            max_concurrency=args.max_concurrency,
            limit=args.limit,
            task_ids=args.task_ids,
            log_llm=args.log_llm,
            review_model=args.review_model,
        )


def run_convert_results(args):
    """Convert simulation results between storage formats."""
    import shutil
    from pathlib import Path

    from realbench.data_model.simulation import Results

    path = Path(args.path)
    current_fmt = Results._detect_format(path)
    target_fmt = args.target_format

    if target_fmt is None:
        target_fmt = "json" if current_fmt == "dir" else "dir"

    if current_fmt == target_fmt:
        print(f"Results at {path} are already in '{target_fmt}' format.")
        return

    print(f"Converting {path}: '{current_fmt}' -> '{target_fmt}'")
    results = Results.load(path)

    meta_path = path if path.suffix == ".json" else path / "results.json"

    if not args.no_backup:
        if current_fmt == "json":
            backup = meta_path.with_suffix(".json.bak")
            shutil.copy2(meta_path, backup)
            print(f"  Backup: {backup}")
        else:
            sims_dir = meta_path.parent / "simulations"
            backup_dir = meta_path.parent / "simulations.bak"
            if sims_dir.exists():
                if backup_dir.exists():
                    shutil.rmtree(backup_dir)
                shutil.copytree(sims_dir, backup_dir)
            backup = meta_path.with_suffix(".json.bak")
            shutil.copy2(meta_path, backup)
            print(f"  Backup: {backup}")
            if backup_dir.exists():
                print(f"  Backup: {backup_dir}")

    if target_fmt == "dir":
        results.save(meta_path, format="dir")
    else:
        sims_dir = meta_path.parent / "simulations"
        results.save(meta_path, format="json")
        if sims_dir.exists():
            shutil.rmtree(sims_dir)

    n = len(results.simulations)
    print(f"  Done. {n} simulation(s) converted to '{target_fmt}' format.")


if __name__ == "__main__":
    main()
