"""Use --method for a released adapter, otherwise pass common backend flags."""
import argparse
from vtg_protocol.generate import generate
from vtg_protocol.protocols import ADAPTERS

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--out", required=True)
p.add_argument("--dataset", default="charades_sta")
p.add_argument("--method", choices=ADAPTERS)
args, extra = p.parse_known_args()
generate(**vars(args), extra=extra)
