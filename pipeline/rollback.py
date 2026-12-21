from __future__ import annotations

import argparse
import sys

from pipeline.common import MODELS_DIR, setup_mlflow
from pipeline.publish import current_champion, switch_champion


def main(to: str | None = None) -> dict:
    mlflow = setup_mlflow()
    champ = current_champion()
    if not champ:
        sys.exit("[rollback] нет выпущенной версии")
    target = to or (champ.get("previous") or {}).get("version")
    if not target:
        sys.exit("[rollback] нет предыдущей версии для отката")
    if not (MODELS_DIR / target / "release.json").exists():
        sys.exit(f"[rollback] версия {target} не выпускалась")
    if target == champ["version"]:
        print(f"[rollback] {target} уже champion, без изменений")
        return champ
    is_rollback = target == (champ.get("previous") or {}).get("version")
    state = switch_champion(mlflow, target, "rollback" if is_rollback else "switch")
    print(f"[rollback] champion: {champ['version']} -> {target} "
          f"(registry v{state['registry_version']}), previous = {champ['version']}")
    return state


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--to", help="версия, на которую откатиться; по умолчанию previous")
    main(p.parse_args().to)
