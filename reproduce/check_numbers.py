"""Verify a local or Hub dataset snapshot against the printed values."""
import argparse
import os
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--download", action="store_true")
    group.add_argument("--data-dir", type=Path)
    p.add_argument("--analysis", choices=["parser_wording", "gain_change", "panels", "timing"])
    args = p.parse_args()
    if args.download:
        from huggingface_hub import snapshot_download
        root = Path(snapshot_download(repo_id="jinzijie-bupt/Whose-Gain-Is-It", repo_type="dataset", local_dir="hf_data"))
    else:
        root = args.data_dir.resolve()
    if not (root / "data/predictions/cells.csv").is_file():
        p.error("Expected a dataset root containing data/predictions/cells.csv")
    os.environ["VTG_SNAPSHOT"] = str(root)
    os.environ["VTG_TIMING_OUT"] = "timing_out"
    import recompute
    if args.analysis:
        import runpy
        import paired
        paired.OUT = Path("added")
        sub = "timing_check/timing_kappa.py" if args.analysis == "timing" else "analysis/" + args.analysis + ".py"
        runpy.run_path(str(Path(__file__).parent / sub), run_name="__main__")
        return 0
    return recompute.verify(recompute.measure.compute())


if __name__ == "__main__":
    sys.exit(main())
