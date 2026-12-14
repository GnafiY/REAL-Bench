"""Transcribe audible agent segments on the right channel, split at caller turns."""

import json
import wave

import httpx
import numpy as np

from realbench.user.office_pilot_caller import office_db_asr_vocabulary
from realbench.utils.api_config import get_api_configuration
from realbench.voice.qwen_asr import transcribe_qwen


async def observe(directory):
    api = get_api_configuration()
    base, model, key = [
        api.value("REALBENCH_ASR_" + suffix)
        for suffix in ("BASE_URL", "MODEL", "API_KEY")
    ]
    db_file = directory / "final_db.json"
    vocabulary = (
        office_db_asr_vocabulary(json.loads(db_file.read_text()))
        if db_file.is_file()
        else None
    )
    events = [
        json.loads(line)
        for line in (directory / "events.jsonl").read_text().splitlines()
    ]
    with wave.open(str(directory / "call.wav")) as stream:
        rate = stream.getframerate()
        samples = np.frombuffer(
            stream.readframes(stream.getnframes()), dtype="<i2"
        ).reshape(-1, 2)[:, 1]
    boundaries = (
        [0]
        + [
            round(e["at_ms"] * rate / 1000)
            for e in events
            if e["event"] == "user_start" and e["step"] > 1
        ]
        + [len(samples)]
    )
    rows = []
    async with httpx.AsyncClient(timeout=60) as client:
        for phase, (a, b) in enumerate(zip(boundaries, boundaries[1:]), 1):
            step = rate // 10
            voiced = [
                i
                for i in range(a, b, step)
                if np.sqrt(np.mean(samples[i : min(i + step, b)].astype(float) ** 2))
                > 65
            ]
            spans = []
            for i in voiced:
                if not spans or i - spans[-1][1] > rate:
                    spans.append([i, i + step])
                else:
                    spans[-1][1] = i + step
            for start, end in spans:
                start, end = max(a, start - step), min(b, end + step)
                result = await transcribe_qwen(
                    client,
                    base,
                    model,
                    key,
                    samples[start:end].tobytes(),
                    rate,
                    "zh",
                    vocabulary=vocabulary,
                    retry_transport=True,
                )
                rows.append(
                    {
                        "after_user_step": phase,
                        "start_ms": round(start * 1000 / rate),
                        "end_ms": round(end * 1000 / rate),
                        "text": result.text,
                    }
                )
    (directory / "played_asr.json").write_text(
        json.dumps({"asr_model": model, "segments": rows}, ensure_ascii=False, indent=2)
        + "\n"
    )
    print(directory.name, rows)
