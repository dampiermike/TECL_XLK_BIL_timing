#!/bin/bash
# TECL / XLK / BIL regime timing — daily runner
#
# Refreshes the price data, verifies it, regenerates the equity curve and trade
# blotter, then emails + texts the day's signal. Logs to logs/daily-*.log and
# sends a heartbeat on success / a failure alert with the tail of the log on any
# non-zero exit.
#
# Run AFTER the close (the freshness check will refuse to pass off an incomplete
# session as current). Suggested cron, 16:40 ET weekdays:
#   40 16 * * 1-5 /Users/you/.../TECL_XLK_TECS_timing/run_daily.sh >/dev/null 2>&1
# On macOS, launchd survives sleep better than cron — see the README section.
#
# Note on execution timing: the backtest fills at the same close the signal is
# computed from. Running post-close means the real fill is the next open, which
# README fragility #3 prices at roughly 3 points of CAGR. The report says so on
# every send; this is a known, quantified gap, not a bug in the runner.

set -eo pipefail

# Load credentials: EODHD_API_TOKEN, GOOGLE_EMAIL, GOOGLE_APP_PASSWORD,
# STOCKS_DIR, GIT_TOKEN, and the optional TECL_TO_EMAIL / TECL_SMS_NUMBERS.
source "$HOME/.bash_profile"

PROJECT_SUBDIR="TECL_XLK_TECS_timing"

if [ -z "$STOCKS_DIR" ]; then
    echo "ERROR: STOCKS_DIR is not set. Add 'export STOCKS_DIR=...' to ~/.bash_profile." >&2
    exit 1
fi

ROOT_DIR="$STOCKS_DIR/$PROJECT_SUBDIR"
if [ ! -d "$ROOT_DIR" ]; then
    echo "ERROR: project directory does not exist: $ROOT_DIR" >&2
    exit 1
fi
cd "$ROOT_DIR"

if [ -z "$EODHD_API_TOKEN" ]; then
    echo "ERROR: EODHD_API_TOKEN is not set — download_data.py cannot run." >&2
    exit 1
fi

# Prefer a project venv if one exists, else the interpreter on PATH.
if [ -x ".venv/bin/python3" ]; then PY=".venv/bin/python3"; else PY="python3"; fi

# DRY_RUN=1 exercises the whole pipeline but sends nothing and pushes nothing.
# Use it to verify a change before letting the cron entry mail real recipients.
DRY_RUN="${DRY_RUN:-0}"
if [ "$DRY_RUN" = "1" ]; then
    echo "*** DRY RUN — no email, no text, no git push ***"
fi

LOG_DIR="logs"
mkdir -p "$LOG_DIR"
TS="$(date '+%Y-%m-%d_%H%M%S')"
LOG_FILE="$LOG_DIR/daily-${TS}.log"

# ── Email alert helper ────────────────────────────────────────────────────────
# Usage: send_alert "subject" "/path/to/body_file"
send_alert() {
    local subject="$1"
    local body_file="$2"
    if [ "$DRY_RUN" = "1" ]; then
        echo "[dry-run] would send alert: $subject"
        return 0
    fi
    "$PY" -c '
import os, sys, smtplib
from email.mime.text import MIMEText
user = os.environ.get("GOOGLE_EMAIL", "")
pw   = os.environ.get("GOOGLE_APP_PASSWORD", "")
if not (user and pw):
    print("send_alert: GOOGLE_EMAIL/GOOGLE_APP_PASSWORD not set — skipping", file=sys.stderr)
    sys.exit(0)
subject = sys.argv[1]
with open(sys.argv[2], "r") as f:
    body = f.read()
msg = MIMEText(body)
msg["Subject"] = subject
msg["From"]    = user
msg["To"]      = user
try:
    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as s:
        s.login(user, pw)
        s.sendmail(user, [user], msg.as_string())
    print(f"alert sent: {subject}")
except Exception as e:
    print(f"alert email failed: {e}", file=sys.stderr)
' "$subject" "$body_file"
}

# ── Snapshot / restore of ./json ──────────────────────────────────────────────
# download_data.py OVERWRITES full histories (never appends — EODHD restates
# adjusted_close on every split, so welding an old file to a new tail fabricates
# split-sized bars). A partial or corrupt fetch would therefore destroy the good
# copy, so take a snapshot first and roll back if the download or the data
# verification fails.
SNAP_DIR=""
snapshot_json() {
    SNAP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/${PROJECT_SUBDIR}_json.XXXXXX")"
    cp -R json/. "$SNAP_DIR"/ 2>/dev/null || true
    echo "json snapshot -> $SNAP_DIR"
}
restore_json() {
    if [ -n "$SNAP_DIR" ] && [ -d "$SNAP_DIR" ]; then
        cp -R "$SNAP_DIR"/. json/ 2>/dev/null && echo "json restored from $SNAP_DIR"
    fi
}

# ── Git publish helper ────────────────────────────────────────────────────────
# Stages the refreshed data and the regenerated outputs, commits, pushes.
# Returns non-zero on failure so the caller can warn without aborting the run.
git_publish() {
    if [ "$DRY_RUN" = "1" ]; then echo "[dry-run] skipping git commit/push"; return 0; fi
    if [ -z "$GIT_TOKEN" ];    then echo "WARN: GIT_TOKEN not set — skipping git push";    return 1; fi
    if [ -z "$GOOGLE_EMAIL" ]; then echo "WARN: GOOGLE_EMAIL not set — skipping git push"; return 1; fi

    git add json results || return 1
    if git diff --cached --quiet; then
        echo "No data changes to commit."
        return 0
    fi
    git -c user.email="$GOOGLE_EMAIL" -c user.name="$GOOGLE_EMAIL" \
        commit -m "Daily data update — $(date '+%Y-%m-%d')" || return 1

    local encoded_user="${GOOGLE_EMAIL//@/%40}"
    local push_url="https://${encoded_user}:${GIT_TOKEN}@github.com/dampiermike/TECL_XLK_BIL_timing.git"
    git -c credential.helper= push "$push_url" HEAD:main || return 1
    echo "Pushed to origin/main."
}

# ── Failure trap ──────────────────────────────────────────────────────────────
on_failure() {
    local rc=$?
    local alert_body="/tmp/${PROJECT_SUBDIR}_fail_$$.txt"
    {
        echo "TECL/XLK daily run FAILED"
        echo "Exit code: $rc"
        echo "Timestamp: $(date)"
        echo "Log file:  $ROOT_DIR/$LOG_FILE"
        echo ""
        echo "No signal email was sent. The position from the last successful"
        echo "run is unchanged — this failure is not a flat/exit instruction."
        echo ""
        echo "─── Last 50 log lines ───"
        tail -n 50 "$LOG_FILE" 2>/dev/null || echo "(no log available)"
    } > "$alert_body"
    send_alert "❌ TECL/XLK daily FAILED (rc=$rc)" "$alert_body"
    rm -f "$alert_body"
    exit $rc
}
trap on_failure ERR

cleanup() { [ -n "$SNAP_DIR" ] && rm -rf "$SNAP_DIR"; }
trap cleanup EXIT

# Taken in the PARENT shell: the block below is piped to tee and so runs in a
# subshell, where an assignment to SNAP_DIR would not survive for cleanup().
snapshot_json > /dev/null

# ── Pipeline (all output tee'd to the log) ────────────────────────────────────
{
    echo "=========================================="
    echo "  TECL/XLK/BIL Daily Run — $(date '+%Y-%m-%d %H:%M:%S')"
    echo "=========================================="

    echo
    echo "── Step 0/5: Snapshot current json/ ──"
    echo "json snapshot -> $SNAP_DIR"

    echo
    echo "── Step 1/5: EODHD full-history download (12 symbols) ──"
    if ! "$PY" download_data.py; then
        echo "download failed — rolling back json/"
        restore_json
        exit 1
    fi

    echo
    echo "── Step 2/5: Freshness check (aborts if any file is stale) ──"
    if ! "$PY" validate_freshness.py; then
        echo "freshness check failed — rolling back json/"
        restore_json
        exit 1
    fi

    echo
    echo "── Step 3/5: Data integrity — TECS split repair + leverage betas ──"
    if ! "$PY" data.py; then
        echo "data verification failed — rolling back json/"
        restore_json
        exit 1
    fi

    echo
    echo "── Step 4/5: Export equity curve + trade blotter ──"
    "$PY" export.py

    echo
    echo "── Step 5/5: Daily signal — email + text ──"
    if [ "$DRY_RUN" = "1" ]; then
        "$PY" daily_signal.py --dry-run
    else
        "$PY" daily_signal.py
    fi

    echo
    echo "── Publish ──"
    git_publish || echo "WARN: git commit/push failed (continuing)"

    echo
    echo "=========================================="
    echo "  Done — $(date '+%Y-%m-%d %H:%M:%S')"
    echo "=========================================="
} 2>&1 | tee "$LOG_FILE"

# ── Heartbeat on success ──────────────────────────────────────────────────────
alert_body="/tmp/${PROJECT_SUBDIR}_ok_$$.txt"
{
    echo "TECL/XLK daily run completed successfully."
    echo "Timestamp: $(date)"
    echo "Log file:  $ROOT_DIR/$LOG_FILE"
    echo ""
    echo "─── Last 30 log lines ───"
    tail -n 30 "$LOG_FILE"
} > "$alert_body"
send_alert "✅ TECL/XLK daily OK" "$alert_body"
rm -f "$alert_body"
