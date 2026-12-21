import argparse
from .parsers import extended
from .protocols import prompt


def main():
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--parse")
    mode.add_argument("--query")
    p.add_argument("--template", default="reference")
    a = p.parse_args()
    print(extended(a.parse) if a.parse is not None else prompt(a.query, a.template))


if __name__ == "__main__":
    main()
