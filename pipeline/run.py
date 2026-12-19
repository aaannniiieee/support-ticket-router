from __future__ import annotations

import argparse
import sys

from pipeline import evaluate, prepare, publish, train, validate


def main(version: str) -> int:
    prepare.main()
    train.main(version)
    evaluate.main(version)
    try:
        validate.main(version)
    except validate.GateBlocked as e:
        print(e)
        print(f"[run] {version}: остановлено на validate, publish не выполнялся")
        return 1
    publish.main(version)
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--version", required=True)
    sys.exit(main(p.parse_args().version))
