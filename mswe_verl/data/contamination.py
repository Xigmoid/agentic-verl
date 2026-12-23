"""D7: repo-level de-contamination against SWE-bench Verified (plan §3.6).

Repo-level blacklist (12 SBV repos) is enforced in build_tasks.py; this module
reports the hit-rate on a sample and writes the machine-checkable manifest:
  data/reports/contamination.json {dataset: {n_total, n_hit, hit_rate, blacklisted_repos}}
Gate: hit_rate > 1% → whole-repo removal already applied; report is for the ledger.

Usage: python -m mswe_verl.data.contamination --raw-dir data/raw --sample 2000
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SBV_REPOS = {
    "django/django", "sympy/sympy", "scikit-learn/scikit-learn", "matplotlib/matplotlib",
    "astropy/astropy", "pytest-dev/pytest", "mwaskom/seaborn", "pydata/xarray",
    "pvlib/pvlib-python", "pydicom/pydicom", "sphinx-doc/sphinx", "requests/requests",
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--sample", type=int, default=2000)
    ap.add_argument("--out", default=str(ROOT / "data" / "reports" / "contamination.json"))
    args = ap.parse_args()

    report = {"sample": args.sample, "gate": "hit_rate <= 1%", "sources": {}}
    for part in sorted(Path(args.raw_dir).glob("*.parquet")):
        df = pd.read_parquet(part)
        if "repo" not in df.columns or len(df) == 0:
            continue
        sample = df.sample(n=min(args.sample, len(df)), random_state=42)
        hits = sample["repo"].isin(SBV_REPOS)
        per_repo = Counter(sample.loc[hits, "repo"])
        rate = float(hits.mean())
        report["sources"][part.stem] = {
            "rows": len(df), "sampled": len(sample), "hit_rate": round(rate, 5),
            "hit_repos": dict(per_repo), "sha256": sha256(part),
        }
        print(f"{part.stem}: hit_rate={rate:.3%} ({int(hits.sum())}/{len(sample)})")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"report -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
