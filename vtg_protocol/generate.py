"""Run the selected HF or vLLM backend in a separate process."""
import subprocess
import sys
from pathlib import Path
from .protocols import adapter, ORDERS

HERE = Path(__file__).with_name("_generation")


def generate(model, out, *, dataset="charades_sta", backend="vllm", fps=2,
             order="video_first", metadata=True, float_index=False,
             template="reference", method=None, extra=()):
    """Use a released adapter or the shared protocol. Extra flags override defaults."""
    if method:
        if float_index:
            raise ValueError("Use the common HF protocol for the index intervention")
        script, args = adapter(method, dataset)
    else:
        if order not in ORDERS or backend not in ("hf", "vllm") or fps <= 0:
            raise ValueError("Invalid clock or presentation")
        if float_index and backend != "hf":
            raise ValueError("The index patch is for HF Qwen2.5-VL")
        script = "clock.py"
        args = ["--backend", backend, "--fps", str(fps), "--order", order,
                "--prompt", template, "--video-meta", "pass" if metadata else "omit",
                "--rope-fix", "float" if float_index else "off"]
    return subprocess.run([sys.executable, str(HERE / script), "--model", str(model),
                           "--out", str(out), "--dataset", dataset, *args, *extra], check=True)
