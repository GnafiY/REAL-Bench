"""Attach controlled R05 capture and scoring to a completed run."""

import asyncio
import json
import tempfile
from pathlib import Path

from loguru import logger

from realbench.data_model.r05 import R05Config, R05Report
from realbench.utils.errors import error_detail


def record_r05(config, results, save_path):
    """Run the configured probe once and publish it with the batch metadata."""
    requested = (config.metrics_config or {}).get("r05")
    if requested is None or save_path is None:
        return

    profile = R05Config.model_validate(requested)
    audio = getattr(config, "audio_native_config", None)
    if audio is None or audio.provider != "qwen_agent":
        report = R05Report(
            status="unavailable",
            config=profile,
            error={"reason": "requires_qwen_agent"},
        )
    else:
        from realbench.adapters.qwen_audio_agent.r05.run import capture
        from realbench.adapters.qwen_audio_agent.r05.score import (
            playback_profile,
            score,
        )

        output = save_path.parent / "artifacts" / "r05"
        try:
            asr = playback_profile(audio.played_audio_asr)
            capture(audio.qwen_agent_config, output, profile)
            summary = asyncio.run(score(output, asr))
            runs = summary["runs"]
            unavailable = sum(run["audio_or_asr_unavailable"] for run in runs)
            status = "complete"
            if unavailable == len(runs):
                status = "unavailable"
            elif unavailable:
                status = "partial"
            report = R05Report(
                status=status,
                config=profile,
                summary="artifacts/r05/summary.json",
                scenarios=summary["scenarios"],
            )
        except Exception as error:
            report = R05Report(
                status="unavailable",
                config=profile,
                error=error_detail(error, include_message=True),
            )
    stored = json.loads(save_path.read_text())
    stored["r05"] = report.model_dump(mode="json", exclude_none=True)
    file = tempfile.NamedTemporaryFile(
        mode="w", dir=save_path.parent, prefix=".results-r05-", delete=False
    )
    temporary = Path(file.name)
    try:
        with file:
            json.dump(stored, file, ensure_ascii=False, indent=2)
        temporary.replace(save_path)
    finally:
        temporary.unlink(missing_ok=True)
    results.r05 = report
    if report.summary:
        logger.info("R05 {} ({})", report.status, save_path.parent / report.summary)
    else:
        logger.warning("R05 unavailable: {}", report.error)
