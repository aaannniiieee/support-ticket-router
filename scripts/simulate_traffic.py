from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.datagen import generate

INVALID = ["", "   ", "!!!", "а" * 1500]
MALICIOUS = ["'; DROP TABLE rentals; --", "<script>alert(1)</script> верните деньги"]
DRIFT = ["Hello, my bike is broken, the chain fell off", "Can I get a refund for the ride?",
         "app crashes on login", "Wie kann ich ein Fahrrad mieten?", "bonjour, mon velo ne marche pas",
         "qwerty asdf zxcv", "ок", "???? а", "хочу самокат вместо велосипеда",
         "тут вообще кто-нибудь работает"]


def build_traffic(n: int, mode: str, seed: int) -> list[str]:
    rng = random.Random(seed)
    if mode == "drift":
        texts = [rng.choice(DRIFT) for _ in range(int(n * 0.7))]
        texts += [r["text"] for r in generate(n // 10 + 1, seed=seed)][: n - len(texts)]
    else:
        texts = [r["text"] for r in generate(n // 5 + 1, seed=seed)][: int(n * 0.9)]
        texts += [rng.choice(INVALID + MALICIOUS) for _ in range(n - len(texts))]
    rng.shuffle(texts)
    return texts


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--url", help="адрес запущенного сервиса; без него запросы идут в приложение in-process")
    p.add_argument("-n", type=int, default=200)
    p.add_argument("--mode", choices=["normal", "drift"], default="normal")
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()

    texts = build_traffic(args.n, args.mode, args.seed)
    if args.url:
        import httpx
        client = httpx.Client(base_url=args.url, timeout=10)
    else:
        from fastapi.testclient import TestClient
        from app.main import app
        client = TestClient(app)
        client.__enter__()
    codes = {}
    for t in texts:
        r = client.post("/predict", json={"text": t})
        codes[r.status_code] = codes.get(r.status_code, 0) + 1
    print(json.dumps({"mode": args.mode, "sent": len(texts), "status_codes": codes}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
