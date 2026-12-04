"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) and writes
{"ranked": [...]} with at most 10 ids of eligible games (visits < 25,000)
most likely to pass 100,000 visits within the next 30 days.

Model: small logistic regression (10 hand-built features, weights fitted
offline on the 6 public tune snapshots by gradient descent, 3000
iterations, L2 0.02) over per-game features:

  1. log-linear slope of daily visits over nonzero days only, shrunk by
     n/(n+2) so a 2-day launch ramp is not mistaken for a trend
  2. log(last-day visits / first nonzero-day visits)
  3. -3 * residual std of the log-linear fit over the last 7 nonzero
     days (0.30 when fewer than 4 nonzero days: a smooth grower breaks
     out, a spiky one fades)
  4. -log(days_since_release)/2
  5. log(median of last 3 daily visits)/5
  6. 10 * favorites/visits
  7. avg_session_min/10
  8. -log(need)/2 with need = (100000 - visits) / (30 * level)
  9. slope * smoothness (slope only means something when smooth)
 10. 2 * log10((visits + 30 * level * 5) / 100000)

Week-type gate from platform drift (total daily visits, last day /
first day, over all games): drift < 1.05 means a no-breakout week,
so the answer is empty. Otherwise the pick count adapts to the
drift: quiet (< 1.3) -> 3, normal (< 1.7) -> 6, viral -> 10, and
only games with breakout probability >= 0.05 are picked.

Usage:
  python3 main.py                 scan /input, write /output/<id>.out
  python3 main.py <in> <out>      single snapshot (local testing)
Env overrides (local testing): MAKEFUN_INPUT_DIR, MAKEFUN_OUTPUT_DIR.

Pure stdlib, no network, no randomness, no clock. Deterministic:
same input bytes always produce the same output bytes. A broken
input still yields {"ranked": []} instead of a crash.
"""

import json
import math
import os
import statistics
import sys

# --- fitted constants (logistic regression refit on the 6 tune cases;
# --- recent-window smoothness variant: rstd over last 7 nonzero days) ---
INTERCEPT = -4.036644635663099
WEIGHTS = [
    0.5175914166739295,
    0.41835179036784753,
    0.36200063507397046,
    0.24030598617212093,
    0.25552251068743165,
    0.3085321354056879,
    0.13584002139408763,
    0.2552733708273679,
    -0.26198598991375843,
    0.31933476005450595,
]
MU = [
    0.023424601793736226,
    0.304296161744056,
    -0.8084564245441577,
    -1.7855646040562314,
    0.9057265339173629,
    0.5170134596148264,
    1.3881494661921707,
    -1.7599196365796212,
    0.01605844915811822,
    -1.4074714374436958,
]
SD = [
    0.07644899911738022,
    0.9689656698225146,
    0.8309098044288105,
    0.7883027846618572,
    0.3408626685113745,
    0.3017317472949517,
    0.7763607906791696,
    0.867324527956465,
    0.04646680680822149,
    1.2951495882643569,
]

ELIGIBLE_MAX_VISITS = 25000
BREAKOUT_TARGET = 100000
DRIFT_EMPTY = 1.05
DRIFT_QUIET = 1.3
DRIFT_NORMAL = 1.7
MIN_PROB = 0.05


def _num(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def game_features(game):
    """The 10 hand-built features for one game record."""
    daily = game.get("daily_visits") or []
    daily = [max(0, _int(v)) for v in daily]
    nonzero = [(i, v) for i, v in enumerate(daily) if v > 0]
    n = len(nonzero)
    visits = _int(game.get("visits"))

    if n >= 2:
        xs = [float(i) for i, _ in nonzero]
        ys = [math.log(v) for _, v in nonzero]
        mx = sum(xs) / n
        my = sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        if sxx > 0:
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
        else:
            slope = 0.0
        # recent smoothness: residuals over the last 7 nonzero days only,
        # so an old launch ramp does not dominate the smoothness signal
        recent = list(zip(xs, ys))[-7:]
        resid = [y - (my + slope * (x - mx)) for x, y in recent]
        rstd = math.sqrt(sum(r * r for r in resid) / len(resid))
    else:
        slope = 0.0
        rstd = 0.30
    if n < 4:
        rstd = 0.30
    slope_shrunk = slope * n / (n + 2.0)

    last3 = daily[-3:] if len(daily) >= 3 else daily
    level = statistics.median(last3) if last3 else 0.0
    level_guarded = max(level, 1.0)
    first_nonzero = nonzero[0][1] if nonzero else 1
    last_day = max(daily[-1] if daily else 0, 1)

    age = max(_int(game.get("days_since_release"), 1), 1)
    fav_ratio = (_num(game.get("favorites")) / visits) if visits > 0 else 0.0
    session = _num(game.get("avg_session_min"))
    need = max((BREAKOUT_TARGET - visits) / (30.0 * level_guarded), 1e-9)
    proj5 = math.log10(max(visits + 30.0 * level * 5.0, 1.0) / BREAKOUT_TARGET)

    return [
        slope_shrunk,
        math.log(last_day / max(first_nonzero, 1)),
        -3.0 * rstd,
        -math.log(age) / 2.0,
        math.log(level_guarded) / 5.0,
        10.0 * fav_ratio,
        session / 10.0,
        -math.log(need) / 2.0,
        slope_shrunk * rstd,
        2.0 * proj5,
    ]


def breakout_probability(game):
    z = INTERCEPT
    feats = game_features(game)
    for w, f, mu, sd in zip(WEIGHTS, feats, MU, SD):
        z += w * (f - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 700 else 1.0
    ez = math.exp(z)
    return ez / (1.0 + ez)


def platform_drift(games):
    """Total daily visits, last day / first day, over all games."""
    first = 0
    last = 0
    for game in games:
        daily = game.get("daily_visits") or []
        if daily:
            first += max(0, _int(daily[0]))
            last += max(0, _int(daily[-1]))
    return (last / first) if first > 0 else 1.0


def rank(snapshot):
    """Ranked list of game ids, at most 10, for one snapshot dict."""
    games = snapshot.get("games") if isinstance(snapshot, dict) else None
    if not isinstance(games, list):
        return []
    drift = platform_drift(games)
    if drift < DRIFT_EMPTY:
        return []
    if drift < DRIFT_QUIET:
        max_picks = 3
    elif drift < DRIFT_NORMAL:
        max_picks = 6
    else:
        max_picks = 10
    scored = []
    for game in games:
        if not isinstance(game, dict):
            continue
        gid = game.get("id")
        if not isinstance(gid, str):
            continue
        if _int(game.get("visits")) >= ELIGIBLE_MAX_VISITS:
            continue
        scored.append((breakout_probability(game), gid))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for prob, gid in scored[:max_picks] if prob >= MIN_PROB]


def process_file(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank(snapshot)
    except Exception:
        ranked = []
    try:
        parent = os.path.dirname(out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")
    except Exception:
        pass


def main(argv):
    if len(argv) >= 3:
        process_file(argv[1], argv[2])
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except Exception:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        case_id = name[:-3]
        process_file(
            os.path.join(in_dir, name),
            os.path.join(out_dir, case_id + ".out"),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
