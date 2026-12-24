"""
nightly_agent.py
================
Self-contained nightly backtest agent for the trading_architecture pipeline.

What it does, in order:
  1. Refresh price data (fresh pull, overwriting the local CSV cache).
  2. Run the existing pipeline (``main.py``) on that fresh data.
  3. Snapshot the resulting ``pipeline_cache.pkl`` into reports/nightly/<run>/.
  4. Summarise the run with Claude and diff it against the previous run.

DESIGN / SAFETY
---------------
* Purely ADDITIVE. It never edits config.py, strategy code, or parameters, and
  never runs execution_engine.py — there is no order path here.
* It ships DISABLED. ``run_nightly`` is a no-op unless the toggle is on (or you
  pass --run-now). Building this does not arm it.
* The toggle + API key live in a single source of truth (.nightly/), shared by
  this CLI, the dashboard section, and the Hermes skill. One engine, two
  front-ends.
* The live pipeline_cache.pkl is written by main.py exactly as it is today; we
  only additionally SNAPSHOT it (temp-write + rename) so each night keeps a
  history. Snapshots never clobber prior runs.

CLI
---
    python nightly_agent.py --status            # show toggle / key / last run
    python nightly_agent.py --enable            # arm the nightly job
    python nightly_agent.py --disable           # disarm it
    python nightly_agent.py --set-key KEY       # store the Anthropic API key
    python nightly_agent.py --run-now           # run once regardless of toggle
    python nightly_agent.py --run-if-enabled    # run only if armed (cron / Hermes)

Run this with the same interpreter the pipeline needs (``py -3.13``).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# ── Paths (anchored to this file so CWD doesn't matter) ────────────────────
REPO         = Path(__file__).resolve().parent
STATE_DIR    = REPO / ".nightly"
STATE_FILE   = STATE_DIR / "state.json"
SECRETS_FILE = STATE_DIR / "secrets.env"
REPORTS_DIR  = REPO / "reports" / "nightly"
CACHE_FILE   = REPO / "pipeline_cache.pkl"

DEFAULT_STATE = {
    "enabled":     False,            # ships OFF
    "schedule":    "02:00",          # informational; the OS task / Hermes cron fires it
    "data_source": "ib",             # "ib" (Gateway, adjusted) or "yfinance"
    "model":       "claude-opus-4-8",
    "last_run":    None,
    "last_status": None,
}

# Metric names we pull out of the pipeline cache for the digest (best-effort).
KNOWN_METRICS = {
    "sharpe_ratio", "sharpe", "observed_sharpe",
    "total_return_pct", "total_return", "annual_return_pct", "annual_return",
    "cagr", "max_drawdown_pct", "max_drawdown",
    "num_trades", "n_trades", "win_rate", "volatility_pct",
}

# Models that accept adaptive thinking + the effort knob.
_THINKING_MODELS = ("claude-opus-4", "claude-sonnet-4-6", "claude-fable-5")


# ── State + secrets ────────────────────────────────────────────────────────
def load_state() -> dict:
    state = dict(DEFAULT_STATE)
    if STATE_FILE.is_file():
        try:
            state.update(json.loads(STATE_FILE.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            pass
    return state


def save_state(state: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = STATE_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, STATE_FILE)


def get_api_key() -> str | None:
    """Anthropic key: secrets file first, then environment."""
    if SECRETS_FILE.is_file():
        for line in SECRETS_FILE.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("ANTHROPIC_API_KEY="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    return os.environ.get("ANTHROPIC_API_KEY") or None


def set_api_key(key: str) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = SECRETS_FILE.with_suffix(".env.tmp")
    tmp.write_text(f"ANTHROPIC_API_KEY={key.strip()}\n", encoding="utf-8")
    os.replace(tmp, SECRETS_FILE)
    try:                       # best-effort lock-down (no-op on Windows)
        os.chmod(SECRETS_FILE, 0o600)
    except OSError:
        pass


# ── Pipeline + data refresh (subprocesses, proper env) ─────────────────────
def _run_script(script: str, log_path: Path, timeout: int) -> tuple[bool, str]:
    """Run a repo script under the pipeline's required env; capture output."""
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    try:
        proc = subprocess.run(
            [sys.executable, str(REPO / script)],
            cwd=str(REPO), env=env, text=True,
            capture_output=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return False, f"{script} timed out after {timeout}s"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text((proc.stdout or "") + "\n--- STDERR ---\n" + (proc.stderr or ""),
                        encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
        return False, f"{script} exited {proc.returncode}: {' | '.join(tail)}"
    return True, "ok"


def refresh_data(state: dict, run_dir: Path) -> tuple[bool, str]:
    """Fresh pull, overwriting the CSV cache, so the pipeline runs on new data."""
    script = "refresh_data_ib.py" if state.get("data_source") == "ib" else "refresh_data.py"
    return _run_script(script, run_dir / "refresh.log", timeout=1800)


def run_pipeline(run_dir: Path) -> tuple[bool, str]:
    return _run_script("main.py", run_dir / "pipeline.log", timeout=3600)


# ── Cache → digest → diff ──────────────────────────────────────────────────
def _round(v):
    return round(v, 4) if isinstance(v, float) else v


def _scan_metrics(obj, depth: int = 0, out: dict | None = None) -> dict:
    """Recursively pull known scalar metrics from dicts / simple objects.

    Deliberately does NOT descend into lists (equity curves etc.) — it only
    looks at dict entries and object __dict__s, so it stays cheap and never
    chokes on a DataFrame.
    """
    if out is None:
        out = {}
    if depth > 4:
        return out
    if not isinstance(obj, dict):
        obj = getattr(obj, "__dict__", None)
        if not isinstance(obj, dict):
            return out
    for k, v in obj.items():
        if isinstance(k, str) and k.lower() in KNOWN_METRICS \
                and isinstance(v, (int, float)) and not isinstance(v, bool):
            out.setdefault(k, _round(v))
        elif isinstance(v, dict) or hasattr(v, "__dict__"):
            _scan_metrics(v, depth + 1, out)
    return out


def build_digest(cache: dict) -> dict:
    digest: dict = {}
    for key, val in cache.items():
        if key == "timestamp":
            continue
        metrics = _scan_metrics(val)
        if metrics:
            digest[key] = metrics
    digest["_timestamp"] = cache.get("timestamp")
    return digest


def _previous_digest(current_run_dir: Path) -> dict | None:
    runs = sorted(p for p in REPORTS_DIR.glob("*/digest.json")
                  if p.parent != current_run_dir)
    if not runs:
        return None
    try:
        return json.loads(runs[-1].read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def diff_digests(cur: dict, prev: dict | None) -> dict:
    if not prev:
        return {}
    out: dict = {}
    for strat, metrics in cur.items():
        if strat.startswith("_") or not isinstance(metrics, dict):
            continue
        pm = prev.get(strat, {})
        if not isinstance(pm, dict):
            continue
        for m, v in metrics.items():
            if isinstance(v, (int, float)) and isinstance(pm.get(m), (int, float)):
                delta = round(v - pm[m], 4)
                if delta:
                    out.setdefault(strat, {})[m] = {"now": v, "was": pm[m], "delta": delta}
    return out


def snapshot_cache(run_dir: Path) -> Path | None:
    if not CACHE_FILE.is_file():
        return None
    dest = run_dir / "pipeline_cache.pkl"
    tmp = dest.with_suffix(".pkl.tmp")
    tmp.write_bytes(CACHE_FILE.read_bytes())
    os.replace(tmp, dest)
    return dest


# ── Summarisation (Claude) ─────────────────────────────────────────────────
def summarize(digest: dict, diff: dict, model: str, api_key: str | None):
    if not api_key:
        return None, "no Anthropic API key set (use --set-key or the dashboard)"
    try:
        import anthropic
    except ImportError:
        return None, "anthropic SDK not installed (pip install anthropic)"

    payload = json.dumps(
        {"todays_metrics": digest, "change_vs_previous_run": diff},
        indent=2, default=str,
    )
    system = (
        "You are a quantitative analyst reviewing the nightly run of a "
        "multi-strategy backtest pipeline. Be concise and factual. Report what "
        "the numbers show; do not give investment advice."
    )
    user = (
        "Below are the headline metrics from tonight's run and how they changed "
        "versus the previous run (JSON). Write a short nightly briefing in "
        "Markdown: a one-line headline, compact per-strategy bullets of the key "
        "metrics, and a 'Notable changes' section flagging any meaningful drift "
        "or red flags. Keep it under ~250 words.\n\n"
        f"```json\n{payload}\n```"
    )
    kwargs = dict(
        model=model, max_tokens=4000, system=system,
        messages=[{"role": "user", "content": user}],
    )
    if model.startswith(_THINKING_MODELS):
        kwargs["thinking"] = {"type": "adaptive"}
        kwargs["output_config"] = {"effort": "medium"}

    try:
        resp = anthropic.Anthropic(api_key=api_key).messages.create(**kwargs)
    except Exception as e:                       # noqa: BLE001 — report any API failure
        return None, f"Claude API error: {e}"
    text = next((b.text for b in resp.content if getattr(b, "type", None) == "text"), "")
    return (text or None), (None if text else "empty response")


# ── Orchestrator ───────────────────────────────────────────────────────────
def run_nightly(force: bool = False) -> int:
    state = load_state()
    if not force and not state.get("enabled"):
        print("[nightly] disabled — nothing to do (enable it, or use --run-now)")
        return 0

    run_dir = REPORTS_DIR / datetime.now().strftime("%Y-%m-%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[nightly] run dir: {run_dir}")

    def finish(status: str, code: int) -> int:
        state["last_run"] = datetime.now().isoformat(timespec="seconds")
        state["last_status"] = status
        save_state(state)
        (run_dir / "status.txt").write_text(status + "\n", encoding="utf-8")
        print(f"[nightly] {status}")
        return code

    print(f"[nightly] 1/4 refreshing data ({state.get('data_source')}) …")
    ok, msg = refresh_data(state, run_dir)
    data_note = "fresh"
    if not ok:
        # Gateway being down in the evening is an expected condition, not a
        # failure of the night: the refresh leaves data/ untouched, so run
        # the collection on the cached bars and say so in the status.
        data_note = "cached — refresh failed"
        print(f"[nightly] data refresh failed ({msg}) — continuing on cached data")

    print("[nightly] 2/4 running pipeline …")
    ok, msg = run_pipeline(run_dir)
    if not ok:
        return finish(f"pipeline failed — {msg}", 1)

    print("[nightly] 3/4 snapshotting + digesting …")
    snap = snapshot_cache(run_dir)
    if snap is None:
        return finish("pipeline produced no pipeline_cache.pkl", 1)
    try:
        cache = pickle.loads(snap.read_bytes())
    except Exception as e:                       # noqa: BLE001
        return finish(f"could not read cache snapshot — {e}", 1)
    digest = build_digest(cache)
    (run_dir / "digest.json").write_text(json.dumps(digest, indent=2, default=str),
                                         encoding="utf-8")
    diff = diff_digests(digest, _previous_digest(run_dir))
    (run_dir / "diff.json").write_text(json.dumps(diff, indent=2, default=str),
                                       encoding="utf-8")

    print("[nightly] 4/4 summarising with Claude …")
    summary, err = summarize(digest, diff, state.get("model", "claude-opus-4-8"), get_api_key())
    if summary:
        (run_dir / "summary.md").write_text(summary, encoding="utf-8")
        print("\n" + summary + "\n")
        return finish(f"ok [data: {data_note}]", 0)
    (run_dir / "summary.md").write_text(f"_Summary skipped: {err}_\n", encoding="utf-8")
    return finish(f"ran ok, summary skipped — {err} [data: {data_note}]", 0)


# ── CLI ────────────────────────────────────────────────────────────────────
def _print_status() -> None:
    state = load_state()
    print("Nightly agent status")
    print(f"  enabled     : {state['enabled']}")
    print(f"  data source : {state['data_source']}")
    print(f"  model       : {state['model']}")
    print(f"  API key set : {bool(get_api_key())}")
    print(f"  last run    : {state['last_run']}  ({state['last_status']})")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Nightly backtest agent (off by default).")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--status", action="store_true", help="show toggle / key / last run")
    g.add_argument("--enable", action="store_true", help="arm the nightly job")
    g.add_argument("--disable", action="store_true", help="disarm the nightly job")
    g.add_argument("--set-key", metavar="KEY", help="store the Anthropic API key")
    g.add_argument("--run-now", action="store_true", help="run once regardless of toggle")
    g.add_argument("--run-if-enabled", action="store_true", help="run only if armed (cron/Hermes)")
    args = ap.parse_args(argv)

    if args.status:
        _print_status(); return 0
    if args.enable:
        s = load_state(); s["enabled"] = True; save_state(s)
        print("[nightly] enabled"); return 0
    if args.disable:
        s = load_state(); s["enabled"] = False; save_state(s)
        print("[nightly] disabled"); return 0
    if args.set_key:
        set_api_key(args.set_key); print("[nightly] API key stored"); return 0
    if args.run_now:
        return run_nightly(force=True)
    if args.run_if_enabled:
        return run_nightly(force=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
