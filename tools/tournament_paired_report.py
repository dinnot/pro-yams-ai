"""Tournament report from tournament_paired_{1v1,2v2} output.

Usage: python3 tools/tournament_paired_report.py PREFIX [--title T] [--bootstrap N] [--reference NAME]
Reads PREFIX.json + PREFIX.games.csv; writes PREFIX.report.md and PREFIX.ratings.json.

Elo: Bradley-Terry maximum likelihood over every game (draw = half a win), converted to
Elo units (400 / ln 10), anchored so the field mean is 1500. Confidence intervals: bootstrap
over seed pairs within each pairing (the two games of a seed share dice, so the pair is the
independent unit).
"""
import argparse
import csv
import json
import math
import random
from collections import defaultdict

ELO = 400 / math.log(10)


def fit_bt(n, wins, games, iters=2000, tol=1e-10):
    """MM algorithm (Hunter 2004). wins[i][j]: score of i vs j; games[i][j]: games played."""
    s = [1.0] * n
    for _ in range(iters):
        new = []
        for i in range(n):
            w = sum(wins[i][j] for j in range(n) if j != i)
            d = sum(games[i][j] / (s[i] + s[j]) for j in range(n) if j != i and games[i][j])
            new.append(max(w, 1e-9) / d if d else s[i])
        g = math.exp(sum(math.log(x) for x in new) / n)
        new = [x / g for x in new]
        if max(abs(math.log(a / b)) for a, b in zip(new, s)) < tol:
            s = new
            break
        s = new
    ratings = [ELO * math.log(x) for x in s]
    mean = sum(ratings) / n
    return [1500 + r - mean for r in ratings]


def score_of(m):
    return 1.0 if m > 0 else 0.0 if m < 0 else 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('prefix')
    ap.add_argument('--title', default='Tournament')
    ap.add_argument('--bootstrap', type=int, default=200)
    ap.add_argument('--reference', default=None, help='participant to show Elo differences against')
    a = ap.parse_args()
    meta = json.load(open(a.prefix + '.json'))
    names = [p['name'] for p in meta['participants']]
    kinds = [p['kind'] for p in meta['participants']]
    specs = [p['spec'] for p in meta['participants']]
    n = len(names)
    # Seed pairs per pairing: list of (i, j, [score_i game0, score_i game1], wipes/poisoned per side)
    pair_units = defaultdict(list)
    per = defaultdict(lambda: {'games': 0, 'score': 0.0, 'wins': 0, 'draws': 0, 'wipes': 0, 'poisoned': 0})
    for r in csv.DictReader(open(a.prefix + '.games.csv')):
        i, j, m = int(r['i']), int(r['j']), int(r['margin_i'])
        pair_units[(i, j, int(r['game']) // 2)].append(score_of(m))
        for who, other, sc, wk, pk in ((i, j, score_of(m), 'wipes_i', 'poisoned_i'),
                                        (j, i, 1 - score_of(m), 'wipes_j', 'poisoned_j')):
            pr = per[who]
            pr['games'] += 1; pr['score'] += sc; pr['wins'] += sc == 1.0; pr['draws'] += sc == 0.5
            pr['wipes'] += int(r[wk]); pr['poisoned'] += int(r[pk])
    by_pair = defaultdict(list)
    for (i, j, _), scores in pair_units.items():
        by_pair[(i, j)].append(scores)

    def matrices(sample):
        wins = [[0.0] * n for _ in range(n)]
        games = [[0] * n for _ in range(n)]
        for (i, j), units in sample.items():
            for sc in units:
                t = sum(sc)
                wins[i][j] += t; wins[j][i] += len(sc) - t
                games[i][j] += len(sc); games[j][i] += len(sc)
        return wins, games

    wins, games = matrices(by_pair)
    elo = fit_bt(n, wins, games)
    rng = random.Random(12345)
    boots = []
    for _ in range(a.bootstrap):
        sample = {k: [v[rng.randrange(len(v))] for _ in v] for k, v in by_pair.items()}
        w, g = matrices(sample)
        boots.append(fit_bt(n, w, g, iters=500, tol=1e-8))
    ci = []
    for k in range(n):
        col = sorted(b[k] for b in boots)
        ci.append((col[int(0.025 * len(col))], col[int(0.975 * len(col)) - 1]) if col else (float('nan'),) * 2)
    ref = names.index(a.reference) if a.reference in names else None
    ref_diffs = []
    if ref is not None:
        for k in range(n):
            d = sorted(b[k] - b[ref] for b in boots)
            ref_diffs.append((elo[k] - elo[ref], d[int(0.025 * len(d))], d[int(0.975 * len(d)) - 1]))

    order = sorted(range(n), key=lambda k: -elo[k])
    out = [f"# {a.title}", "",
           f"Variant **{meta['variant']}** · {n} players · {meta['pairs']} pairings × {meta['games_per_pair']} games "
           f"= **{meta['games']:,} games** · paired seeds (both anchors per seed), turn-coupled dice · "
           f"{meta['elapsed_seconds'] / 3600:.2f} h", "",
           "Elo: Bradley–Terry maximum likelihood (draw = ½), field mean anchored at 1500; 95% intervals by "
           f"bootstrap over seed pairs ({a.bootstrap} resamples). Win rate = score over all games (draw = ½). "
           "Wipes: committed Large Sums of this player's side wiped per game; *poisoned* = the shared Small Sum "
           "floor had already reached the Large Sum (the SS/LS blunder).", "",
           "## Standings", ""]
    hdr = "| # | Player | Type | Elo | 95% CI |" + (" Δ vs ref |" if ref is not None else "") + \
          " Win rate | W / D / L | Poisoned wipes/game | All wipes/game |"
    out += [hdr, "|" + "---|" * (hdr.count('|') - 1)]
    rows_json = []
    for rank, k in enumerate(order, 1):
        pr = per[k]
        wr = pr['score'] / pr['games']
        losses = pr['games'] - pr['wins'] - pr['draws']
        line = f"| {rank} | {names[k]} | {kinds[k]} | {elo[k]:.0f} | [{ci[k][0]:.0f}, {ci[k][1]:.0f}] |"
        if ref is not None:
            dd = ref_diffs[k]
            line += f" {dd[0]:+.0f} [{dd[1]:+.0f}, {dd[2]:+.0f}] |"
        line += (f" {100 * wr:.2f}% | {pr['wins']} / {pr['draws']} / {losses} |"
                 f" {pr['poisoned'] / pr['games']:.3f} | {pr['wipes'] / pr['games']:.3f} |")
        out.append(line)
        rows_json.append({'rank': rank, 'name': names[k], 'kind': kinds[k], 'spec': specs[k], 'elo': elo[k],
                          'elo_ci95': ci[k], 'win_rate': wr, 'games': pr['games'], 'wins': pr['wins'],
                          'draws': pr['draws'], 'losses': losses,
                          'poisoned_wipes_per_game': pr['poisoned'] / pr['games'],
                          'wipes_per_game': pr['wipes'] / pr['games'],
                          **({'elo_vs_reference': ref_diffs[k]} if ref is not None else {})})
    out += ["", "## Head-to-head score (row player vs column player)", ""]
    short = [f"{r}" for r in range(1, n + 1)]
    out.append("| # | Player | " + " | ".join(short) + " |")
    out.append("|---|---|" + "---|" * n)
    for rank, k in enumerate(order, 1):
        cells = []
        for k2 in order:
            if k2 == k:
                cells.append("—")
            else:
                g = games[k][k2]
                cells.append(f"{100 * wins[k][k2] / g:.1f}" if g else "")
        out.append(f"| {rank} | {names[k]} | " + " | ".join(cells) + " |")
    out += ["", "## Participants", "", "| Player | Source |", "|---|---|"]
    out += [f"| {names[k]} | `{specs[k]}` ({kinds[k]}) |" for k in order]
    open(a.prefix + '.report.md', 'w').write("\n".join(out) + "\n")
    json.dump({'meta': meta, 'ratings': rows_json}, open(a.prefix + '.ratings.json', 'w'), indent=2)
    print("\n".join(out[:len(order) + 12]))


if __name__ == '__main__':
    main()
