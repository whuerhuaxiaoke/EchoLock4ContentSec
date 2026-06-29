from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser(prog="echolock")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train")
    sub.add_parser("eval")
    sub.add_parser("infer")
    sub.add_parser("demo")
    args, rest = ap.parse_known_args()
    if args.cmd == "train":
        from echolock.train import main as f
    elif args.cmd == "eval":
        from echolock.eval import main as f
    elif args.cmd == "infer":
        from echolock.infer import main as f
    else:
        from echolock.demo import main as f
    f(rest)


if __name__ == "__main__":
    main()
