#!/usr/bin/env python3
"""score.py - command-line entry point of the paper's scorer; same arguments as vtg_score.py.

vtg_score.py consists of the v2 scorer followed by the parser-extension override appended at the end of the file. When
vtg_score.py itself is run as a script, its main() executes before the override is defined, so it scores with the
original lenient parser (identical to vtg_score_v2.py). Importing the module first defines the override, as in our
analysis scripts, and main() then uses the extended lenient parser (and the ptHit derived from it) of the paper.
Usage: python score.py out1.json [out2.json ...] [--parser strict|lenient|both] [--B 2000] [--echo]
"""
import vtg_score

if __name__ == '__main__':
    vtg_score.main()
