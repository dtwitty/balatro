#!/usr/bin/env python3
"""Welch's t-test between two hyperfine JSON exports.

Usage: compare.py <a.json> <b.json>
Treats <a> as baseline and <b> as the candidate. Prints means, sigma, n,
percent change, t statistic, and two-sided p-value.

No SciPy dependency — uses a survival-function approximation good enough
for the n=30 sample sizes we use.
"""

import json
import math
import sys
from statistics import mean, stdev


def load(path: str):
    with open(path) as f:
        data = json.load(f)
    times = data["results"][0]["times"]
    return times


def welch(a, b):
    na, nb = len(a), len(b)
    ma, mb = mean(a), mean(b)
    sa, sb = stdev(a), stdev(b)
    va, vb = sa * sa, sb * sb
    se = math.sqrt(va / na + vb / nb)
    t = (mb - ma) / se if se > 0 else 0.0
    # Welch–Satterthwaite degrees of freedom
    num = (va / na + vb / nb) ** 2
    den = (va * va) / (na * na * (na - 1)) + (vb * vb) / (nb * nb * (nb - 1))
    df = num / den if den > 0 else 1.0
    return ma, sa, na, mb, sb, nb, t, df


def two_sided_p(t: float, df: float) -> float:
    """Approximation of the Student-t two-sided p-value.

    Uses the relationship to the regularized incomplete beta function via a
    continued-fraction expansion. Good to ~1e-6 for df >= 5.
    """
    x = df / (df + t * t)
    # Regularized incomplete beta I_x(df/2, 1/2) via continued fraction
    a, b = df / 2.0, 0.5

    def betacf(x: float, a: float, b: float) -> float:
        max_it = 200
        eps = 3.0e-16
        qab = a + b
        qap = a + 1.0
        qam = a - 1.0
        c = 1.0
        d = 1.0 - qab * x / qap
        if abs(d) < 1e-300:
            d = 1e-300
        d = 1.0 / d
        h = d
        for m in range(1, max_it + 1):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1.0 + aa * d
            if abs(d) < 1e-300:
                d = 1e-300
            c = 1.0 + aa / c
            if abs(c) < 1e-300:
                c = 1e-300
            d = 1.0 / d
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1.0 + aa * d
            if abs(d) < 1e-300:
                d = 1e-300
            c = 1.0 + aa / c
            if abs(c) < 1e-300:
                c = 1e-300
            d = 1.0 / d
            h *= d * c
            if abs(d * c - 1.0) < eps:
                break
        return h

    if x <= 0.0 or x >= 1.0:
        return 0.0 if x <= 0.0 else 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        ix = bt * betacf(x, a, b) / a
    else:
        ix = 1.0 - bt * betacf(1.0 - x, b, a) / b
    return ix  # already two-sided since the symmetric tail relation cancels


def main():
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        sys.exit(64)
    a = load(sys.argv[1])
    b = load(sys.argv[2])
    ma, sa, na, mb, sb, nb, t, df = welch(a, b)
    p = two_sided_p(t, df)
    delta = (mb - ma) / ma * 100.0 if ma > 0 else 0.0
    print(f"baseline ({sys.argv[1]}): mean={ma:.4f}s sigma={sa:.4f}s n={na}")
    print(f"this     ({sys.argv[2]}): mean={mb:.4f}s sigma={sb:.4f}s n={nb}")
    print(f"delta:   {delta:+.2f}%   t={t:.3f}   df={df:.1f}   p={p:.3g}")


if __name__ == "__main__":
    main()
