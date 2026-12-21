"""Prompt registry and presentation rules."""
import json
from pathlib import Path
import shlex


def _read(name):
    return json.loads(Path(__file__).with_name(name + ".json").read_text("utf8"))


WORDINGS = _read("wordings")
REFERENCE = WORDINGS["reference"]["text"]
for i in range(1, 19):
    WORDINGS[f"W{i}"]["written_after_analysis"] = i >= 7
TEMPLATES = {**_read("prompts"), **_read("prompts_rebuttal"), **WORDINGS}
ADAPTERS = _read("adapters")
ORDERS = ("video_first", "text_first")


def prompt(query, name="reference", duration=0):
    p = TEMPLATES[name]
    if p.get("qclean") == "timelens":
        query = " ".join(query.split()).strip(".").strip()
    return p["text"].replace("{q}", query).replace("{dur}", f"{duration:.2f}")


def adapter(method, dataset="charades_sta"):
    cfg = ADAPTERS[method]
    flags = shlex.split(cfg["flags"])
    if dataset == "charades_sta" and method == "TVG-R1":
        flags[flags.index("--max-frames") + 1] = "64"
    return cfg["script"], ["--backend", cfg["backend"], *flags]
