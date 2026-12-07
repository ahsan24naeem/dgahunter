"""Send synthetic traffic to a running DGAHunter API (for monitoring demos and load checks).

  python scripts/simulate_traffic.py --url http://localhost:8000 --profile normal --n 400
  python scripts/simulate_traffic.py --url http://localhost:8000 --profile drift  --n 400 --check-drift

profile normal: replays real domains from the Phase-1 test split (data/processed/test.csv, from `dvc pull`)
                -> same distribution as the drift reference, so no drift is expected; falls back to a
                synthetic benign/DGA mix when the file is absent
profile drift : long hex/digit-heavy names (e.g. a new DGA family) -> shifts input features and predictions
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import string
import time
from pathlib import Path

import requests

BENIGN = """google youtube facebook wikipedia amazon twitter instagram linkedin reddit netflix microsoft apple
yahoo bing github stackoverflow whatsapp zoom office live paypal ebay adobe dropbox spotify pinterest tumblr
wordpress cnn bbc nytimes theguardian forbes bloomberg reuters espn imdb booking airbnb tripadvisor walmart target
bestbuy ikea nike adidas samsung huawei xiaomi oracle salesforce slack notion figma canva medium quora twitch
discord telegram baidu yandex alibaba tencent naver daraz careem foodpanda olx dawn geo jang hbl meezan habib
ucp lums nust fast pucit harvard stanford mit berkeley oxford cambridge coursera udemy khanacademy duolingo""".split()
TLDS = ["com", "net", "org", "pk", "co.uk", "io", "ru", "info", "biz", "cn"]


def benign() -> str:
    name = random.choice(BENIGN)
    if random.random() < 0.3:
        name = random.choice(["mail.", "www.", "shop.", "news.", "my"]) + name
    return f"{name}.{random.choice(TLDS[:6])}"


def dga_letters() -> str:
    return "".join(random.choices(string.ascii_lowercase, k=random.randint(10, 18))) + "." + random.choice(TLDS)


def dga_hex() -> str:
    return "".join(random.choices("0123456789abcdef", k=random.randint(24, 40))) + "." + random.choice(TLDS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--profile", choices=["normal", "drift"], default="normal")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--check-drift", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--domains-file", default="data/processed/test.csv")
    args = ap.parse_args()
    random.seed(args.seed)
    if args.profile == "drift":
        gen = dga_hex
    elif Path(args.domains_file).exists():
        with open(args.domains_file) as f:
            pool = [row["domain"] for row in csv.DictReader(f)]
        print(f"replaying real domains from {args.domains_file} ({len(pool)} available)")
        gen = lambda: random.choice(pool)  # noqa: E731
    else:
        print("test split not found -> synthetic benign/DGA mix (expect some drift)")
        gen = lambda: benign() if random.random() < 0.5 else dga_letters()  # noqa: E731

    sent, t0, risks = 0, time.time(), {}
    while sent < args.n:
        domains = [gen() for _ in range(min(args.batch, args.n - sent))]
        if random.random() < 0.05:
            domains.append("bad$domain")  # a few invalid requests -> exercises error metrics
        r = requests.post(f"{args.url}/predict", json={"domains": domains}, timeout=30)
        if r.ok:
            for p in r.json()["predictions"]:
                risks[p["risk"]] = risks.get(p["risk"], 0) + 1
        sent += len(domains)
    print(f"sent {sent} domains in {time.time() - t0:.1f}s; risk counts {risks}")
    if args.check_drift:
        r = requests.post(f"{args.url}/monitoring/drift", timeout=120)
        print(json.dumps(r.json(), indent=2))


if __name__ == "__main__":
    main()
