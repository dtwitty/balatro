#!/usr/bin/env python3
"""Two-proportion z-test on two play-many output files.

Usage: compare-e1.py <baseline.txt> <candidate.txt>

Each input is the .txt file produced by `bench.sh ... e1`. One line per
target like:

  target=1000 sims=5000 N=400 wins=287 rate=0.7175 ci95=[0.6731,0.7578]

For each (target, sims) pair present in both files, prints:

  target=T sims=S
    baseline:  wins=X / N  rate=R  ci95=[lo,hi]
    candidate: wins=Y / M  rate=R' ci95=[lo,hi]
    delta=+dpp   z=z   p=p

No SciPy dependency. The normal-tail p-value uses math.erfc.
"""

import math
import re
import sys
from typing import Dict, Tuple

LINE_RE = re.compile(
    r"^target=(?P<target>\d+)\s+"
    r"sims=(?P<sims>\d+)\s+"
    r"N=(?P<n>\d+)\s+"
    r"wins=(?P<wins>\d+)\s+"
    r"rate=(?P<rate>[\d.]+)\s+"
    r"ci95=\[(?P<lo>[\d.]+),(?P<hi>[\d.]+)\]"
)


def load(path: str) -> Dict[Tuple[int, int], Tuple[int, int, float, float]]:
    """Return {(target, sims): (wins, n, ci_lo, ci_hi)}."""
    out: Dict[Tuple[int, int], Tuple[int, int, float, float]] = {}
    with open(path) as f:
        for line in f:
            m = LINE_RE.match(line.strip())
            if not m:
                continue
            target = int(m["target"])
            sims = int(m["sims"])
            wins = int(m["wins"])
            n = int(m["n"])
            lo = float(m["lo"])
            hi = float(m["hi"])
            out[(target, sims)] = (wins, n, lo, hi)
    if not out:
        raise SystemExit(f"no parseable lines in {path}")
    return out


def two_sided_p(z: float) -> float:
    """Two-sided p-value for standard-normal z."""
    return math.erfc(abs(z) / math.sqrt(2.0))


def two_proportion_z(w1: int, n1: int, w2: int, n2: int) -> Tuple[float, float]:
    """Pooled two-proportion z-test; returns (z, p)."""
    p1 = w1 / n1
    p2 = w2 / n2
    p_pool = (w1 + w2) / (n1 + n2)
    se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2))
    if se == 0.0:
        return (0.0, 1.0)
    z = (p2 - p1) / se
    return (z, two_sided_p(z))


def main() -> None:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        sys.exit(64)
    a = load(sys.argv[1])
    b = load(sys.argv[2])
    keys = sorted(set(a) & set(b))
    if not keys:
        raise SystemExit("no overlapping (target, sims) pairs")
    for key in keys:
        target, sims = key
        wa, na, alo, ahi = a[key]
        wb, nb, blo, bhi = b[key]
        ra = wa / na
        rb = wb / nb
        delta_pp = (rb - ra) * 100.0
        z, p = two_proportion_z(wa, na, wb, nb)
        print(f"target={target} sims={sims}")
        print(f"  baseline:  wins={wa}/{na}  rate={ra:.4f}  ci95=[{alo:.4f},{ahi:.4f}]")
        print(f"  candidate: wins={wb}/{nb}  rate={rb:.4f}  ci95=[{blo:.4f},{bhi:.4f}]")
        print(f"  delta={delta_pp:+.2f}pp   z={z:+.3f}   p={p:.3g}")


if __name__ == "__main__":
    main()
