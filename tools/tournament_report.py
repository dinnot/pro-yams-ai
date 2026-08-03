#!/usr/bin/env python3
"""Tournament analysis with confidence intervals.

Captures a tournament from the UI API (or reads a saved JSON) and reports what
is statistically distinguishable. The tournament manager keeps state only in
memory and has no persistence, so the raw JSON is always written to disk first.

WHY NOT JUST THE UI TABLE
The UI reports point estimates. With 2500-5000 games per pairing the standard
error on a single head-to-head cell is ~0.7-1.0pp, which is the same size as
the effects this project is chasing -- so a bare number invites reading noise
as signal. Worse, a single pairwise column exaggerates: D-70k measured 47.1%
head-to-head against SP10-500k (-4.2 SE, "clearly behind") while sitting only
22 ELO below it on the pooled fit. Pooling across the whole field is a much
lower-variance view of the same data.

WHAT IS REPORTED
  * Overall win rate with a Wilson score interval (correct near 0 and 1,
    unlike the Wald interval).
  * ELO from a Bradley-Terry fit, with a percentile CI from a parametric
    bootstrap: resample every pairing as Binomial(games, p_hat), refit, repeat.
  * ELO *differences* against a chosen reference, with CIs. Differences are
    what the questions are actually about, and their CIs are tighter than
    those of the absolute ratings because the shared normalisation cancels.
  * Head-to-head cells annotated with significance against 50%.

The Bradley-Terry point estimate reproduces src/ui/static/js/tournament.js
computeElos() exactly (300 MM iterations, 0.5 pseudo-count against a virtual
opponent of strength 1, geometric-mean normalisation, 400*log10, mean 1500),
so numbers stay comparable with what the UI shows.

CAVEAT: Bradley-Terry assumes transitivity. If bot A systematically counters B
while losing to C, a single rating per bot cannot express that, and the
head-to-head matrix will show it where the ratings cannot. Read both.

Usage:
    tournament_report.py                      # live API, saves raw JSON
    tournament_report.py saved.json           # re-analyse a capture
    tournament_report.py saved.json --ref SP10-500k --boot 1000
"""
import argparse
import json
import math
import random
import sys
import urllib.request

REG, ITERS, SMIN, SMAX = 0.5, 300, 1e-4, 1e4


# --------------------------------------------------------------------------
# Bradley-Terry
# --------------------------------------------------------------------------
def fit_elos(ids, wins, pairs, iters=ITERS):
    """MM fit. `wins[a]` = wins + 0.5*draws; `pairs[a][b]` = games played."""
    n = len(ids)
    if n == 0:
        return {}
    if n == 1:
        return {ids[0]: 1500.0}
    strength = {i: 1.0 for i in ids}
    for _ in range(iters):
        nxt = {}
        for a in ids:
            denom = REG / (strength[a] + 1.0)
            sa = strength[a]
            for b, g in pairs[a].items():
                denom += g / (sa + strength[b])
            s = (wins[a] + REG) / denom if denom > 0 else sa
            nxt[a] = min(max(s, SMIN), SMAX)
        norm = math.exp(sum(math.log(v) for v in nxt.values()) / n)
        strength = {i: nxt[i] / norm for i in ids}
    elos = {i: 400.0 * math.log10(strength[i]) for i in ids}
    off = 1500.0 - sum(elos.values()) / n
    return {i: elos[i] + off for i in ids}


def extract(ids, grid):
    wins, pairs = {i: 0.0 for i in ids}, {i: {} for i in ids}
    for a in ids:
        for b in ids:
            if a == b:
                continue
            m = grid.get(a, {}).get(b)
            if not m or m["games"] == 0:
                continue
            wins[a] += m["wins_a"] + 0.5 * m["draws"]
            pairs[a][b] = m["games"]
    return wins, pairs


def bootstrap_elos(ids, grid, reps, seed=0):
    """Parametric bootstrap: resample each pairing as Binomial(games, p_hat).

    Each unordered pair is resampled ONCE and the result mirrored, because the
    two grid cells for (a,b) and (b,a) are the same games reported twice --
    resampling them independently would understate the variance.
    """
    rng = random.Random(seed)
    unordered = []
    for idx, a in enumerate(ids):
        for b in ids[idx + 1:]:
            m = grid.get(a, {}).get(b)
            if m and m["games"]:
                unordered.append((a, b, m["games"], m["wins_a"], m["draws"]))
    draws_out = []
    for _ in range(reps):
        wins = {i: 0.0 for i in ids}
        pairs = {i: {} for i in ids}
        for a, b, g, wa, d in unordered:
            decisive = g - d
            p = (wa / decisive) if decisive else 0.5
            wa_s = sum(1 for _ in range(decisive) if rng.random() < p) if decisive else 0
            wins[a] += wa_s + 0.5 * d
            wins[b] += (decisive - wa_s) + 0.5 * d
            pairs[a][b] = g
            pairs[b][a] = g
        draws_out.append(fit_elos(ids, wins, pairs, iters=120))
    return draws_out


# --------------------------------------------------------------------------
# Interval helpers
# --------------------------------------------------------------------------
def wilson(w, n, z=1.96):
    """Wilson score interval — correct behaviour near 0 and 1."""
    if n == 0:
        return (0.0, 0.0)
    p = w / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def pct(xs, q):
    if not xs:
        return float("nan")
    s = sorted(xs)
    k = max(0, min(len(s) - 1, int(round(q * (len(s) - 1)))))
    return s[k]


def stars(lo, hi):
    """Significance marker for an interval that should exclude the null."""
    return "" if lo <= 0 <= hi else "*"


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", nargs="?", default="http://127.0.0.1:8095/api/tournament/status")
    ap.add_argument("--save", default="tournament_raw.json")
    ap.add_argument("--ref", default=None, help="reference bot NAME for delta columns")
    ap.add_argument("--boot", type=int, default=500, help="bootstrap replicates")
    ap.add_argument("--title", default="")
    args = ap.parse_args()

    if args.source.endswith(".json"):
        data = json.load(open(args.source))
    else:
        data = json.loads(urllib.request.urlopen(args.source, timeout=60).read())
        json.dump(data, open(args.save, "w"), indent=1)
        print(f"(raw JSON -> {args.save})\n")

    parts = data["participants"]
    ids = [p["id"] for p in parts]
    names = {p["id"]: p["name"] for p in parts}
    grid = data["grid"]
    if not ids:
        print("no participants")
        return

    wins, pairs = extract(ids, grid)
    elos = fit_elos(ids, wins, pairs)
    boots = bootstrap_elos(ids, grid, args.boot) if args.boot > 0 else []

    rows = []
    for i in ids:
        g = w = l = d = 0
        marg = 0.0
        for b, m in grid.get(i, {}).items():
            g += m["games"]; w += m["wins_a"]; l += m["wins_b"]; d += m["draws"]
            marg += m["avg_margin_a"] * m["games"]
        lo, hi = wilson(w + 0.5 * d, g)
        eb = [bd[i] for bd in boots]
        rows.append(dict(id=i, name=names[i], games=g, w=w, l=l, d=d,
                         wr=(w + 0.5 * d) / g if g else 0.0, wlo=lo, whi=hi,
                         margin=marg / g if g else 0.0, elo=elos[i],
                         elo_lo=pct(eb, .025), elo_hi=pct(eb, .975)))
    rows.sort(key=lambda r: -r["elo"])

    if args.title:
        print(f"=== {args.title} ===")
    tot = sum(r["games"] for r in rows) // 2
    print(f"{len(ids)} participants, {tot:,} games, {args.boot} bootstrap replicates\n")

    print(f"{'#':<3}{'Bot':<14}{'W-L-D':>18}{'Win%':>7}{'  95% CI':>16}"
          f"{'Margin':>9}{'ELO':>6}{'  95% CI':>16}")
    for k, r in enumerate(rows, 1):
        ci = f"[{100*r['wlo']:.1f},{100*r['whi']:.1f}]"
        eci = f"[{r['elo_lo']:.0f},{r['elo_hi']:.0f}]" if boots else "—"
        print(f"{k:<3}{r['name']:<14}{f'{r[chr(119)]}-{r[chr(108)]}-{r[chr(100)]}':>18}"
              f"{100*r['wr']:>6.1f}%{ci:>16}{r['margin']:>+9.0f}{r['elo']:>6.0f}{eci:>16}")

    # ---- deltas against a reference -------------------------------------
    ref_id = None
    if args.ref:
        for i in ids:
            if names[i] == args.ref or i == args.ref:
                ref_id = i
    if ref_id is None:
        ref_id = rows[0]["id"]
    print(f"\nELO relative to {names[ref_id]} (* = 95% CI excludes 0):")
    for r in rows:
        if r["id"] == ref_id:
            continue
        diffs = [bd[r["id"]] - bd[ref_id] for bd in boots] if boots else []
        dlo, dhi = (pct(diffs, .025), pct(diffs, .975)) if diffs else (float('nan'),) * 2
        h2h = grid.get(r["id"], {}).get(ref_id)
        hs = ""
        if h2h and h2h["games"]:
            n = h2h["games"]; wv = h2h["wins_a"] + 0.5 * h2h["draws"]
            lo, hi = wilson(wv, n)
            hs = f"   h2h {100*wv/n:5.2f}% [{100*lo:.1f},{100*hi:.1f}] over {n:,}"
        print(f"  {r['name']:<14}{r['elo']-elos[ref_id]:>+8.0f}"
              f"  [{dlo:>+6.0f},{dhi:>+6.0f}] {stars(dlo,dhi):<2}{hs}")

    # ---- head-to-head ----------------------------------------------------
    print("\nHead-to-head win% (row vs col; * = 95% CI excludes 50%):")
    order = [r["id"] for r in rows]
    print(f"{'':<14}" + "".join(f"{names[c][:9]:>11}" for c in order))
    for a in order:
        cells = ""
        for b in order:
            if a == b:
                cells += f"{'—':>11}"
                continue
            m = grid.get(a, {}).get(b)
            if not m or not m["games"]:
                cells += f"{'·':>11}"
                continue
            n = m["games"]; wv = m["wins_a"] + 0.5 * m["draws"]
            lo, hi = wilson(wv, n)
            mark = "" if lo <= 0.5 <= hi else "*"
            cells += f"{100*wv/n:>9.1f}{mark:<2}"
        print(f"{names[a][:13]:<14}{cells}")


if __name__ == "__main__":
    main()
