"""Office scenario types and paths to the frozen input data."""

from pathlib import Path

# Wheels include the two fixtures inside the package. In a checkout they live in data/.
DATA_DIR = Path(__file__).resolve().parent / "data"
if not DATA_DIR.is_dir():
    DATA_DIR = Path(__file__).resolve().parents[2] / "data"


PREVIOUS_ONLINE_PROTOCOL = "office-goal-driven-v1"
ONLINE_PROTOCOL = "office-goal-driven-v4"


def fixed_audio_steps(case, protocol=ONLINE_PROTOCOL):
    """Return authored acoustic intervention steps, or None for a legacy recipe."""
    if "fixed_audio_steps" in case:
        steps = set(case["fixed_audio_steps"])
        if not steps <= set(range(1, len(case["user_script"]) + 1)):
            raise ValueError("Fixed audio step outside the user script")
        return steps
    # In the frozen four-turn main set the disfluency stimulus is always step 2.
    cid = case["case_id"]
    if (
        len(cid) == 3
        and cid.startswith("M")
        and cid[1:].isdigit()
        and 1 <= int(cid[1:]) <= 50
        and len(case["user_script"]) == 4
        and case.get("factor") in {"同句改口", "整词重复"}
    ):
        if protocol == PREVIOUS_ONLINE_PROTOCOL and case["factor"] == "整词重复":
            return set()
        return {2}
    return None


def legacy_pilot() -> Path:
    """Locate the original two-case pilot in the REAL-Bench checkout."""
    from realbench.config import DEFAULT_API_CONFIG_DIR

    return Path(DEFAULT_API_CONFIG_DIR).parent / "data/results/office-pilot-v1"


SCENES = {
    "A": "任务查询 → 对旁人说一句无关的话 → 回到原问题",
    "B": "先提不完整或口误的查询 → 补充/纠正关键条件 → 再问最终目标",
    "C": "先问整月获批总额 → 在途改口只算某个类别 → 追问该类别金额",
    "D2": "查询后存入私人备忘 → 在途明确取消写入 → 改为只要口头答案",
    "E1": "先查询第一项 → 在途追加一个需要另一种工具的独立问题 → 两项都要",
}
