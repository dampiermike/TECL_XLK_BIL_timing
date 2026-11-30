#!/usr/bin/env python3
"""
Daily signal for the TECL / XLK / BIL regime timing strategy.

Replays the locked config from final.py over the full history and reports what
today's close says to hold, why, and whether that is a change from the position
currently in force.

Timing convention (identical to engine.run_weights, so the report and the
backtest cannot disagree):

    weights dated day t are HELD OVER day t+1

so the last row of the weight frame -- dated today's close -- is the position to
be in for tomorrow, and the second-to-last row is what is owned right now. The
"action" is the difference between the two.

Execution note: the backtest fills at the SAME close the signal is computed from
(README fragility #3 -- each day of delay costs ~3 points of CAGR). EOD data is
not available until after that close, so a post-close run realistically fills at
the next open. The report states this rather than papering over it.

Sends a full report by email and a <=160 char summary by iMessage/SMS, matching
the Nitro++ daily runner. Use --dry-run to print without sending.
"""

import argparse
import os
import smtplib
import subprocess
import sys
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

import numpy as np
import pandas as pd

_base = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _base)

from data import load_all
from engine import run_weights, metrics
from strategy import build_features
import strategy2
from final import PARAMS, PARAMS_CONSERVATIVE, START

SIGNAL_TICKER = "XLK"
RISK_ASSETS = ["TECL", "TECS", "XLK"]


# ── Email / SMS config ────────────────────────────────────────────────────────
# Recipients default to the account owner only. Widen them from ~/.bash_profile
# with comma-separated lists rather than editing this file:
#   export TECL_TO_EMAIL="a@x.com,b@y.com"
#   export TECL_SMS_NUMBERS="+12225551212,+13335551212"
#   export TECL_SMS_FORCE="+13335551212"   # send as SMS, not iMessage
GMAIL_USER = os.environ.get("GOOGLE_EMAIL", "dampiermike@gmail.com")
GMAIL_PASS = os.environ.get("GOOGLE_APP_PASSWORD", "")


def _env_list(name, default):
    raw = os.environ.get(name, "")
    vals = [x.strip() for x in raw.split(",") if x.strip()]
    return vals or list(default)


TO_EMAIL = _env_list("TECL_TO_EMAIL", [GMAIL_USER])
SMS_NUMBERS = _env_list("TECL_SMS_NUMBERS", ["+12256144680"])
SMS_FORCE = set(_env_list("TECL_SMS_FORCE", []))


# ──────────────────────────────────────────────────────────────────────────────
# Signal computation
# ──────────────────────────────────────────────────────────────────────────────
def compute(params=PARAMS):
    """Return everything the report needs, computed once."""
    prices, returns = load_all()
    f = build_features(prices, SIGNAL_TICKER)
    w = strategy2.vol_target_weights(f, params, returns)
    bt = run_weights(returns, w, start=START)

    # the raw (pre-confirmation, pre-breaker) ladder and its two overrides, so
    # the report can say WHICH stage is responsible for the current target
    raw_lvl = strategy2.long_ladder(f, params)
    k = int(params.get("confirm_up", 1))
    if params.get("confirm_style", "asym") == "sym":
        conf_lvl = strategy2._sym_confirm(raw_lvl, k) if k > 1 else raw_lvl
    else:
        conf_lvl = raw_lvl.rolling(k, min_periods=k).min() if k > 1 else raw_lvl
    breaker = strategy2.circuit_breaker(f, params)

    return dict(prices=prices, returns=returns, f=f, w=w, bt=bt,
                raw_lvl=raw_lvl, conf_lvl=conf_lvl, breaker=breaker,
                params=params)


def state_label(row):
    """'75% TECL / 25% BIL' style label for one row of the weight frame."""
    risk = {a: float(row.get(a, 0.0)) for a in RISK_ASSETS}
    a = max(risk, key=risk.get)
    if risk[a] <= 1e-9:
        return "BIL", 1.0, "100% BIL (cash)"
    wt = risk[a]
    if wt >= 0.9999:
        return a, wt, f"100% {a}"
    return a, wt, f"{wt:.0%} {a} / {1 - wt:.0%} BIL"


def run_start(series, i):
    """First index position of the constant run of `series` ending at i."""
    j = i
    while j > 0 and series.iloc[j - 1] == series.iloc[i]:
        j -= 1
    return j


# ──────────────────────────────────────────────────────────────────────────────
# Report
# ──────────────────────────────────────────────────────────────────────────────
W = 74


def _rule(ch="─"):
    return ch * W


def _hdr(txt, ch="═"):
    pad = (W - len(txt) - 2) // 2
    return ch * pad + f" {txt} " + ch * (W - pad - len(txt) - 2)


def _yn(ok):
    return "✓" if ok else "✗"


def build_report(c):
    f, w, bt, p = c["f"], c["w"], c["bt"], c["params"]
    today = w.index[-1]
    today_str = str(today.date())
    fx = f.loc[today]

    # signal row (today's close -> hold tomorrow) vs the position in force today
    sig_asset, sig_w, sig_lbl = state_label(w.iloc[-1])
    cur_asset, cur_w, cur_lbl = state_label(w.iloc[-2])
    changed = (sig_asset, round(sig_w, 4)) != (cur_asset, round(cur_w, 4))

    if changed:
        if cur_asset == "BIL":
            action = f"BUY {sig_lbl}"
        elif sig_asset == "BIL":
            action = f"SELL {cur_asset} -> {sig_lbl}"
        else:
            action = f"SWITCH {cur_lbl} -> {sig_lbl}"
    else:
        action = f"HOLD {sig_lbl}"

    out = []
    out.append(_rule("═"))
    out.append(_hdr(f"TECL / XLK / BIL TIMING  ·  DAILY SIGNAL  ·  {today_str}"))
    out.append(_rule("═"))
    out.append("")
    out.append(f"  ACTION            :  {action}")
    out.append(f"  Signal from       :  {today_str} close  ({SIGNAL_TICKER})")
    out.append(f"  Backtest fills at :  that same close  "
               f"(post-close run => next open in practice, ~3 pts CAGR drag)")
    out.append("")

    # ── position currently in force ──────────────────────────────────────────
    held = w.shift(1).reindex(bt.index)
    lbl = held.round(4).astype(str).agg("|".join, axis=1)
    i = len(lbl) - 1
    j = run_start(lbl, i)
    entry_date = bt.index[j]
    eq = bt["equity"]
    since = float(eq.iloc[i] / eq.iloc[j - 1] - 1) if j > 0 else float(eq.iloc[i] - 1)

    out.append("  " + _rule("─"))
    out.append(f"  POSITION IN FORCE TODAY")
    out.append("  " + _rule("─"))
    out.append(f"  Holding           :  {cur_lbl}")
    out.append(f"  Since             :  {str(entry_date.date())}  ({i - j + 1} trading days)")
    out.append(f"  Return since entry:  {since:+.2%}")
    out.append("")

    # ── how the target was produced ──────────────────────────────────────────
    raw = c["raw_lvl"]
    conf = c["conf_lvl"]
    cb_on = bool(c["breaker"].loc[today])
    raw_now = strategy2.INV.get(raw.loc[today], "—")
    conf_now = strategy2.INV.get(conf.loc[today], "—")
    ri = raw.index.get_loc(today)
    rj = run_start(raw, ri)
    run_len = ri - rj + 1
    k = int(p.get("confirm_up", 1))

    out.append("  " + _rule("─"))
    out.append(f"  SIGNAL CHAIN  (as of {today_str} close)")
    out.append("  " + _rule("─"))
    out.append(f"  1. Raw ladder     :  {raw_now}   (day {run_len} of this run)")
    # the hint only means something when the raw ladder is trying to MOVE the
    # confirmed state -- if they already agree, the run length is irrelevant
    pending = f"   <- would flip to {raw_now} in {k - run_len} more day(s)" \
        if (conf_now != raw_now and run_len < k) else ""
    out.append(f"  2. Confirmed ({k}d) :  {conf_now}{pending}")
    out.append(f"  3. Circuit breaker:  {'ON  -> FORCE BIL' if cb_on else 'off'}")
    out.append(f"  => TARGET         :  {sig_lbl}")
    out.append("")

    # ── gates ────────────────────────────────────────────────────────────────
    px = float(fx["px"])
    sma = float(fx[f"sma{p['trend_n']}"])
    prox = float(fx[f"prox{p['prox_n']}"])
    roc = float(fx[f"roc{p['mom_n']}"])
    volp = float(fx[f"volpct{p['vol_n']}"])
    slope = float(fx[f"slope{p['trend_n']}"])
    rsi = float(fx[f"rsi{p.get('rsi_n', 14)}"])
    hi = px / prox if prox > 0 else np.nan          # the 60-day high prox is measured against

    out.append("  " + _rule("─"))
    out.append("  GATES")
    out.append("  " + _rule("─"))

    def gate(group, cond, ok, detail):
        mark = ok if isinstance(ok, str) else _yn(ok)
        out.append(f"  {group:<9}{cond:<24}{mark:<4}{detail}")

    gate("TREND", f"px > SMA{p['trend_n']}",
         px > sma * (1 + p.get("trend_buffer", 0.0)),
         f"{px:,.2f} vs {sma:,.2f}  ({px / sma - 1:+.2%})")
    gate("BREAKOUT", f"prox{p['prox_n']} >= {p['prox_thr']:.2f}", prox >= p["prox_thr"],
         f"{prox:.4f}  ({p['prox_n']}d high {hi:,.2f}, need {hi * p['prox_thr']:,.2f})")
    gate("", f"roc{p['mom_n']} > {p['mom_thr']:.2f}", roc > p["mom_thr"], f"{roc:+.2%}")
    gate("", f"volpct{p['vol_n']} <= {p['vol_max']:.2f}", volp <= p["vol_max"], f"{volp:.3f}")
    gate("", f"slope{p['trend_n']} > 0", slope > 0, f"{slope:+.5f}")
    gate("", f"rsi{p.get('rsi_n', 14)} <= {p['rsi_max']}", rsi <= p["rsi_max"], f"{rsi:.1f}")
    gate("BREAKER", f"volpct{p['vol_n']} >= {p['cb_vol_pct']:.2f}", "ON" if cb_on else "off",
         f"{volp:.3f}" + ("   -> forces BIL" if cb_on else ""))
    gate("CONFIRM", f"state persists {k}d", run_len >= k,
         f"raw {raw_now} for {run_len} day(s)")
    out.append("")

    # ── what it would take to change ─────────────────────────────────────────
    out.append("  " + _rule("─"))
    out.append("  DISTANCE TO RE-ENTRY")
    out.append("  " + _rule("─"))
    need_xlk = sma * (1 + p.get("trend_buffer", 0.0))
    out.append(f"  To hold {SIGNAL_TICKER}      :  px > {need_xlk:,.2f}"
               f"  ({need_xlk / px - 1:+.2%} from {px:,.2f})")
    need_tecl = hi * p["prox_thr"]
    out.append(f"  To hold TECL      :  px > {need_tecl:,.2f}"
               f"  ({need_tecl / px - 1:+.2%})  AND volpct{p['vol_n']} <= {p['vol_max']:.2f}"
               f"  (now {volp:.3f})")
    if cb_on:
        out.append(f"  Breaker clears at :  volpct{p['vol_n']} < {p['cb_vol_pct']:.2f}"
                   f"  (now {volp:.3f})  -- until then everything above is moot")
    out.append("")

    # ── performance ──────────────────────────────────────────────────────────
    m = metrics(bt, c["returns"]["BIL"], "final")
    dd = float(eq.iloc[-1] / eq.cummax().iloc[-1] - 1)
    ytd_idx = eq.index[eq.index.year == today.year]
    ytd = float(eq.iloc[-1] / eq.loc[:ytd_idx[0]].iloc[-2] - 1) if len(ytd_idx) and \
        len(eq.loc[:ytd_idx[0]]) > 1 else np.nan
    r = bt["ret"]
    out.append("  " + _rule("─"))
    out.append(f"  STRATEGY TO DATE  ({m['start']} -> {m['end']})")
    out.append("  " + _rule("─"))
    out.append(f"  Equity            :  {m['final_x']:,.2f}x")
    out.append(f"  CAGR / maxDD      :  {m['CAGR']:.1%}  /  {m['maxDD']:.1%}")
    out.append(f"  Sharpe / Calmar   :  {m['Sharpe']:.2f}  /  {m['Calmar']:.2f}")
    out.append(f"  Current drawdown  :  {dd:+.2%}")
    if not np.isnan(ytd):
        out.append(f"  YTD {today.year}          :  {ytd:+.2%}")
    out.append(f"  Last 5 days       :  {float((1 + r.tail(5)).prod() - 1):+.2%}"
               f"   |  21 days: {float((1 + r.tail(21)).prod() - 1):+.2%}")
    out.append("")

    # ── recent signal history ────────────────────────────────────────────────
    out.append("  " + _rule("─"))
    out.append("  LAST 10 SESSIONS")
    out.append("  " + _rule("─"))
    out.append(f"  {'date':<12}{'held':<20}{'signal':<20}{'ret_net':>9}{'equity':>10}")
    for d in bt.index[-10:]:
        _, _, h = state_label(held.loc[d].fillna(0.0))
        _, _, s = state_label(w.loc[d])
        out.append(f"  {str(d.date()):<12}{h:<20}{s:<20}"
                   f"{bt['ret'].loc[d]:>+8.2%} {bt['equity'].loc[d]:>9.2f}x")
    out.append("")

    # conservative sizing note -- CPCV folds prefer tecl_w=0.70 (README)
    if sig_asset == "TECL":
        cw = PARAMS_CONSERVATIVE["tecl_w"]
        out.append(f"  Conservative variant (tecl_w={cw:.2f}): "
                   f"{cw:.0%} TECL / {1 - cw:.0%} BIL")
        out.append("")

    out.append(_rule("═"))
    out.append("  Signals are computed on XLK's close and held over the next session.")
    out.append("  TECS is deliberately unused -- see tecs_verdict.py.")
    out.append(_rule("═"))

    return "\n".join(out), today_str, action, changed, sig_lbl, cur_lbl


def build_subject(today_str, action, changed):
    flag = "🔔 " if changed else ""
    return f"{flag}TECL/XLK Signal {today_str}: {action}"


def build_sms(today_str, action, changed, cb_on):
    short = today_str[2:]
    msg = f"TECL/XLK {short}: {action}"
    if not changed and cb_on:
        msg += " (breaker on)"
    return msg[:160]


# ──────────────────────────────────────────────────────────────────────────────
# Delivery
# ──────────────────────────────────────────────────────────────────────────────
def send_email(subject, body_text):
    if not GMAIL_PASS:
        print("send_email: GOOGLE_APP_PASSWORD not set — skipping")
        return
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = GMAIL_USER
    msg["To"] = ", ".join(TO_EMAIL)
    msg.attach(MIMEText(body_text, "plain"))
    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(GMAIL_USER, GMAIL_PASS)
        server.sendmail(GMAIL_USER, TO_EMAIL, msg.as_string())


def send_imessage(numbers, body):
    """Same AppleScript relay Nitro uses: body passed as argv so quotes and
    newlines cannot break the script literal."""
    for num in numbers:
        service_type = "SMS" if num in SMS_FORCE else "iMessage"
        script = (
            "on run argv\n"
            '  tell application "Messages"\n'
            f"    set svc to first service whose service type = {service_type}\n"
            f'    send (item 1 of argv) to participant "{num}" of svc\n'
            "  end tell\n"
            "end run"
        )
        try:
            subprocess.run(["osascript", "-e", script, body],
                           check=True, capture_output=True, timeout=30)
            print(f"  iMessage sent to {num} ({service_type})")
        except subprocess.TimeoutExpired:
            print(f"  WARNING: iMessage to {num} timed out after 30s — not delivered")
        except subprocess.CalledProcessError as e:
            err = e.stderr.decode(errors="replace").strip() if e.stderr else "(no detail)"
            print(f"  WARNING: iMessage to {num} FAILED — not delivered: {err}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true",
                    help="print the report; send nothing")
    ap.add_argument("--no-sms", action="store_true", help="email only")
    ap.add_argument("--no-email", action="store_true", help="sms only")
    ap.add_argument("--conservative", action="store_true",
                    help="use PARAMS_CONSERVATIVE (tecl_w=0.70)")
    args = ap.parse_args()

    params = PARAMS_CONSERVATIVE if args.conservative else PARAMS
    c = compute(params)
    body, today_str, action, changed, _, _ = build_report(c)
    print(body)

    cb_on = bool(c["breaker"].iloc[-1])
    subject = build_subject(today_str, action, changed)
    sms = build_sms(today_str, action, changed, cb_on)

    if args.dry_run:
        print(f"\n[dry-run] subject: {subject}")
        print(f"[dry-run] sms    : {sms}")
        print(f"[dry-run] would email {TO_EMAIL}, text {SMS_NUMBERS}")
        return

    if not args.no_email:
        print(f"\nSending email to {TO_EMAIL} ...")
        send_email(subject, body)
        print("Email sent.")
    if not args.no_sms:
        print(f"Sending iMessage/SMS to {SMS_NUMBERS}: {sms}")
        send_imessage(SMS_NUMBERS, sms)


if __name__ == "__main__":
    main()
