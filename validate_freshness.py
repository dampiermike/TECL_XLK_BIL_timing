#!/usr/bin/env python3
"""
Freshness assertion for the ./json/ price files.

Called from run_daily.sh after download_data.py so that a silently-stale fetch
fires the failure-email trap instead of producing a confident signal off last
week's prices.

Three independent checks, because they fail differently:

  1. AGE      -- the newest traded ticker is no older than the expected last
                 NYSE session (holiday-aware; see _last_session).
  2. AGREEMENT-- every traded ticker ends on that same date. A partial fetch
                 where XLK is current but TECL is two days behind is the
                 dangerous case: the backtest would happily ffill it.
  3. SANITY   -- row count did not shrink, and the last bar has a positive
                 close. Guards against EODHD returning a truncated payload.

Index files (VIX/VXN/IRX) are allowed to lead by a day -- EODHD stamps them
with the current session while it is still open -- and to lag by one, since
they are signal-only inputs here and none is used by the locked config.

Usage:
    python3 validate_freshness.py
    python3 validate_freshness.py --expected-date 2026-08-03
    python3 validate_freshness.py --tolerance-days 1
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

JSON_DIR = Path(__file__).resolve().parent / "json"

# Files the locked strategy actually reads. These must be exact.
TRADED = ["XLK", "TECL", "BIL"]  # TECS dropped 2026-08-19 (a6e2ccc): not downloaded, never held
# Signal/context files. Present but not on the critical path -- looser bounds.
SUPPORT = ["QQQ", "SPY", "TLT", "HYG", "SHY"]
INDICES = ["VIX", "VXN", "IRX"]

INDEX_LEAD_DAYS = 1   # indices may be stamped one session ahead
SUPPORT_LAG_DAYS = 1  # non-critical equities may lag one session

MIN_ROWS = {"XLK": 6000, "TECL": 4000, "TECS": 4000, "BIL": 4000,
            "QQQ": 6000, "SPY": 6000, "TLT": 5000, "HYG": 4000, "SHY": 5000,
            "VIX": 6000, "VXN": 6000, "IRX": 6000}


# ── Expected last NYSE session ───────────────────────────────────────────────
def _nyse_holidays(year: int) -> set[date]:
    """NYSE full-day closures. Built from rules rather than a hard-coded table
    so this does not silently expire at the end of the year."""
    import calendar

    def nth_weekday(month, weekday, n):
        """n-th `weekday` of `month`; n<0 counts back from the end."""
        days = [d for d in range(1, calendar.monthrange(year, month)[1] + 1)
                if date(year, month, d).weekday() == weekday]
        return date(year, month, days[n if n < 0 else n - 1])

    def observed(d):
        """Saturday holidays observe Friday, Sunday holidays observe Monday."""
        if d.weekday() == 5:
            return d - timedelta(days=1)
        if d.weekday() == 6:
            return d + timedelta(days=1)
        return d

    # Easter (Anonymous Gregorian algorithm) -> Good Friday is 2 days before
    a, b, c = year % 19, year // 100, year % 100
    d_, e = b // 4, b % 4
    g = (8 * b + 13) // 25
    h = (19 * a + b - d_ - g + 15) % 30
    i, k = c // 4, c % 4
    lterm = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 19 * lterm) // 433
    month = (h + lterm - 7 * m + 90) // 25
    day = (h + lterm - 7 * m + 33 * month + 19) % 32
    good_friday = date(year, month, day) - timedelta(days=2)

    return {
        observed(date(year, 1, 1)),        # New Year's Day
        nth_weekday(1, 0, 3),              # MLK Day
        nth_weekday(2, 0, 3),              # Presidents' Day
        good_friday,
        nth_weekday(5, 0, -1),             # Memorial Day
        observed(date(year, 6, 19)),       # Juneteenth (2022+)
        observed(date(year, 7, 4)),        # Independence Day
        nth_weekday(9, 0, 1),              # Labor Day
        nth_weekday(11, 3, 4),             # Thanksgiving
        observed(date(year, 12, 25)),      # Christmas
    }


def _trading_day_on_or_before(d: date) -> date:
    hol = _nyse_holidays(d.year) | _nyse_holidays(d.year - 1)
    while d.weekday() >= 5 or d in hol:
        d -= timedelta(days=1)
    return d


# EODHD posts the day's bar shortly after the 16:00 ET close; allow settling time.
CLOSE_ET = (16, 30)


def _last_session(today: date | None = None) -> date:
    """Most recent COMPLETED NYSE session.

    Today counts only once the market has closed. Without this the check fires a
    false "stale" every time it is run intraday -- the data is not late, the
    session simply has not happened yet.
    """
    if today is not None:
        return _trading_day_on_or_before(today)

    from datetime import datetime
    try:
        from zoneinfo import ZoneInfo
        now_et = datetime.now(ZoneInfo("America/New_York"))
    except Exception:                       # no tzdata -- fall back to local time
        now_et = datetime.now()
    d = _trading_day_on_or_before(now_et.date())
    if d == now_et.date() and (now_et.hour, now_et.minute) < CLOSE_ET:
        d = _trading_day_on_or_before(d - timedelta(days=1))
    return d


# ── File inspection ──────────────────────────────────────────────────────────
def inspect(name: str) -> dict:
    path = JSON_DIR / f"{name}.json"
    if not path.exists():
        return {"ok": False, "err": "file missing"}
    try:
        rows = json.loads(path.read_text())
    except Exception as e:
        return {"ok": False, "err": f"unreadable: {e}"}
    if not isinstance(rows, list) or not rows:
        return {"ok": False, "err": "empty or not a list"}
    last = rows[-1]
    try:
        last_date = date.fromisoformat(last["date"])
    except Exception as e:
        return {"ok": False, "err": f"bad last date: {e}"}
    return {"ok": True, "rows": len(rows), "last": last_date,
            "close": last.get("close"), "path": path}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--expected-date", help="YYYY-MM-DD override for the expected session")
    ap.add_argument("--tolerance-days", type=int, default=0,
                    help="extra trading-day slack allowed on the traded tickers")
    ap.add_argument("--today", help="YYYY-MM-DD; pretend this is today, post-close (testing)")
    args = ap.parse_args()

    today = date.fromisoformat(args.today) if args.today else None
    if args.expected_date:
        expected = date.fromisoformat(args.expected_date)
    else:
        expected = _last_session(today)

    # tolerance is expressed in sessions, so walk back that many
    floor = expected
    for _ in range(max(0, args.tolerance_days)):
        floor = _last_session(floor - timedelta(days=1))

    print(f"Expected last session: {expected}"
          + (f"  (accepting back to {floor})" if floor != expected else ""))
    print()

    info = {n: inspect(n) for n in TRADED + SUPPORT + INDICES}
    problems: list[str] = []

    for name in TRADED + SUPPORT + INDICES:
        r = info[name]
        if not r["ok"]:
            print(f"  {name:<6} ERROR  {r['err']}")
            problems.append(f"{name}: {r['err']}")
            continue

        if name in TRADED:
            lo, hi = floor, expected
        elif name in SUPPORT:
            lo, hi = _last_session(floor - timedelta(days=SUPPORT_LAG_DAYS)), expected
        else:
            lo = _last_session(floor - timedelta(days=INDEX_LEAD_DAYS))
            hi = expected + timedelta(days=INDEX_LEAD_DAYS)

        stale = not (lo <= r["last"] <= hi)
        thin = r["rows"] < MIN_ROWS.get(name, 0)
        bad_close = not (isinstance(r["close"], (int, float)) and r["close"] > 0)

        flags = []
        if stale:
            flags.append(f"STALE (want {lo}..{hi})")
        if thin:
            flags.append(f"TOO FEW ROWS (< {MIN_ROWS.get(name)})")
        if bad_close:
            flags.append(f"BAD CLOSE ({r['close']!r})")

        status = "ok" if not flags else "  ".join(flags)
        print(f"  {name:<6} {r['rows']:>6} rows  last {r['last']}  {status}")
        if flags:
            problems.append(f"{name}: {'; '.join(flags)}")

    # cross-ticker agreement on the traded set -- the partial-fetch case
    traded_dates = {n: info[n]["last"] for n in TRADED if info[n]["ok"]}
    if len(set(traded_dates.values())) > 1:
        detail = ", ".join(f"{n}={d}" for n, d in sorted(traded_dates.items()))
        print(f"\n  DISAGREEMENT among traded tickers: {detail}")
        problems.append(f"traded tickers disagree on last date: {detail}")

    print()
    if problems:
        print(f"FRESHNESS CHECK FAILED ({len(problems)} problem(s)):")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("FRESHNESS CHECK PASSED — all files current.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
