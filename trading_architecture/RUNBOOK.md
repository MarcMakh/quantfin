# QuantFin Paper-Trading Runbook

Operating guide for the automated paper-trading week (armed 2026-07-03).
Account: IB paper account via IB Gateway, port 4002.

## The weekly rhythm at a glance

| When | What | Who does it |
|---|---|---|
| Sunday evening (or Mon pre-market) | Log into IB Gateway (password + 2FA tap) | **You** — the only manual step |
| Weekdays 15:45 | "QuantFin Paper Execution" places paper orders from last night's signals | Automatic |
| Weekdays 18:30 | "QuantFin Nightly Agent" pulls fresh IB data + rebuilds the pipeline | Automatic |
| Nightly ~23:45 | Gateway auto-restarts itself, stays authenticated | Automatic (needs Auto-restart mode) |

There is **no separate "nighttime logon"** — the 18:30 data-collection run rides
the Gateway session you opened on Sunday. IB has no API key; the logged-in
Gateway process *is* the credential.

## One-time setup (already done — verify once)

1. IB Gateway installed (`C:\Jts`), paper login created in Client Portal
   (Settings → Paper Trading Account).
2. Gateway → Configure → Settings → API → Settings:
   ✅ Enable ActiveX and Socket Clients · ✅ Port **4002** ·
   ❌ **Uncheck Read-Only API** · ✅ Trust 127.0.0.1.
3. Gateway → Configure → Settings → **Lock and Exit → select "Auto restart"**
   (NOT auto-logoff — the default logs you out daily and kills the week).
4. Both Windows scheduled tasks exist ("QuantFin Paper Execution" 15:45,
   "QuantFin Nightly Agent" 18:30, weekdays, wake-from-sleep enabled).
5. Nightly agent armed: `py -3.13 nightly_agent.py --status` → enabled: True.

## Running with a computer that turns off (intermittent mode)

Step-by-step printable version: `notebooks/QuantFin_Step_by_Step_Checklist.docx`
(fun narrative version: `notebooks/QuantFin_Night_Ops_Field_Manual.docx`).
Quick green light after any Gateway login: double-click `Health_Check.bat`
(NAV=$1,000,000 = connected; $100,000 = not logged in). The essentials:

- **Golden window: 15:40 → 18:45 ET weekdays.** PC on + Gateway logged in
  inside it; outside it, sleep or shut down freely.
- **Every boot costs one Gateway login** (password + 2FA) — sessions don't
  survive shutdown. Boot before 15:40, log in, done.
- **Missed days self-heal:** execution fires at 15:45 sharp or not at all
  (never late — and `--send` refuses to transmit outside Mon–Fri 09:30–15:55 ET,
  so nothing can queue overnight); the 18:30 nightly run auto-catches-up when
  the PC next powers on. Gateway down → graceful skip. A whole week off = zero
  trades, zero breakage.
- Tasks can wake a *sleeping* PC (WakeToRun is on), but not a powered-off one.
- **Manual trigger: double-click `Night_Run.bat`** any evening — it checks
  Gateway, offers to launch it for fresh data (or proceeds on cache), then
  runs the full collection and reports in the console window.

## Weekly launch procedure — always-on mode (Sunday evening, ~5 minutes)

1. **PC on, log into Windows, leave it on all week.** Locking the screen and
   turning the monitor off are fine; sleep is the enemy — Gateway sessions do
   not reliably survive it. Recommended once:
   `powercfg /change standby-timeout-ac 0` (never sleep while plugged in).
2. **Launch IB Gateway** → choose "IB API" (not FIX) → paper username +
   password → approve the 2FA prompt on your phone. This is the one
   authentication of the week; auto-restart carries it through Friday.
3. **30-second health check** (optional but recommended):
   ```
   py -3.13 execution_engine.py
   ```
   Dry-run: prints the current order plan and should show NAV ≈ 1,000,000
   (connected) rather than the $100,000 offline fallback. Places nothing.

## What to do daily (2 minutes)

- **Tick your trades** (the one non-optional step if you want new positions
  today): app → **📡 Live Broker → 🗳 Trade Approvals** → tick → 💾 Save.
  Tick nothing = no new positions; 🛡 protection runs itself regardless.
- Dashboard: `launch_app.bat` (or `py -3.13 run_app.py --app-only`) →
  **📡 Live Broker** tab for NAV/positions, or any tab for signals.
- Execution log: `.nightly\execution_scheduler.log` (human) and
  `execution_log.jsonl` (structured, one line per run).
- Nightly log: `.nightly\scheduler.log`; run artifacts in `reports\nightly\`.

## Trade approvals (the tick-to-trade gate)

`require_approval=True`, scope `all`. Two buttons sit at the top of the
approvals panel: **🩺 Run health check** (read-only status: connection, NAV,
positions, fills, kill switch — or double-click `Health_Check.bat`) and
**🔄 Refresh proposals** (rebuilds the proposal list from the latest data —
click it in the morning before ticking, since the list otherwise dates from
the previous 15:45 run). Every proposed order appears in the table
(📡 Live Broker → 🗳 Trade Approvals) with a category label:

- **🛡 Protection rows** (stop-loss / take-profit / trailing-stop exits,
  drawdown brake, manual flatten) — **pre-ticked, run automatically** even if
  you never log in. Untick one + Save to veto that specific action for the
  next run.
- **Strategy rows** (strategy entry, position increase, signal exit,
  rebalance trim) — transmit **only if you tick them**. Tick nothing =
  nothing trades that day; unticked trades re-propose the next day.

Two save buttons: **💾 Save decisions** (exactly your ticks) and
**✅ Approve ALL trades** (one click allows every proposed row — the fast
path when the whole book looks right). Decisions are single-use (consumed
after a transmitting run) and expire after 36h. To go fully automatic
again: `require_approval=False` (or `approval_scope="increases"` to gate
only new/bigger positions).

## Controls

- **Pause trading instantly:** create an empty file named `HALT_TRADING` in
  the project root. Every armed run aborts while it exists. Delete to resume.
- **Go to cash (close everything):** `py -3.13 execution_engine.py --send --flatten`
  — empty target book, reconciliation sells/covers every position. Same gates
  and market-hours window as a normal run. Use before withdrawals.
- **Automatic de-risking (always on):** detected `high_vol`/`unknown` regime
  halves gross exposure; NAV −10% from its tracked peak flattens to cash and
  **latches** by creating `HALT_TRADING` itself (delete the file to resume —
  the peak re-arms from the fire-time NAV). Knobs: `config.EXECUTION derisk_*`.
- **Withdrawing money (live account, later):** the API cannot touch bank
  transfers — by IB design. Flatten via the app to raise cash, then withdraw
  in IB Client Portal → Transfer & Pay (2FA). Nothing in this repo can move
  money out of the account.
- Pause the whole nightly pipeline: `py -3.13 nightly_agent.py --disable`.
- Pause a scheduled task: Task Scheduler → right-click task → Disable.
- Manual dry-run anytime: `py -3.13 execution_engine.py` (always safe).

## Trading policy (config.EXECUTION)

- **Long-only:** the live book never opens short positions (sell-signals are
  not held; pair strategies are skipped — they need a short leg). Closing an
  existing short is always allowed. `long_only=False` re-enables shorts.
- **Blacklist:** `never_trade=["VXX"]` — volatility ETNs stay research-only.
- Stop-loss −8% / take-profit +20% / **trailing stop** (arms after +5%, exits
  on a 6% give-back from the position's peak — e.g. peaked +15% → locks in
  ~+8%) per position; regime + drawdown de-risking to cash (see Controls).
  All knobs in `config.EXECUTION`.
- **Records:** every fill → `reports\trades_journal.jsonl`; every connected
  run's NAV/positions snapshot → `reports\account_history.jsonl`. Both are
  charted in the dashboard's 📡 Live Broker tab (Trade Journal section).
- **Capital tiers:** allocation adapts to live NAV automatically — under
  $10K: 3 concentrated positions + 2% churn floor; $10–25K: 4 positions;
  $25–100K: 5 positions, 1% churn; above: base config. Nothing to configure
  when going live with any amount — the run prints which tier applied.

## Risk profiles (🛡 Conservative / 🚀 Growth)

One sidebar toggle switches the system's *posture* — same validated signals,
different risk budget. The base config **is** the Conservative profile;
Growth (`config.RISK_PROFILES`) applies: 25% per-name cap (was 20%),
**take-profit off** (winners run; the trailing stop — 10% give-back after
+8% — becomes the exit), stop-loss −10%, high-vol de-risk ×0.7 (was ×0.5),
drawdown brake −12% (was −10%, still latches), strategy allocation cap 55%
(was 40%), $50K order clip. Still long-only, no leverage; approval gate,
kill switch and market-hours guard are identical in both.

- **Switch:** dashboard sidebar → *Live* → **Risk profile** radio. Takes
  effect at the *next* runs — 18:30 pipeline (allocation cap) and 15:45
  execution (everything else). Stored in `.nightly\risk_profile.json`;
  missing/corrupt file = Conservative, always.
- **Which to use:** the **Advisor** badge next to the toggle — 🟢 conditions
  favor Growth / 🟡 mixed, hold current / 🔴 favor Conservative — built from
  the detected regime, Markov P(HIGH_VOL, 63d), live drawdown vs NAV peak,
  and realized NAV vol (expand *Advisor signals* for the reasons). It only
  advises — the toggle is always your click. Rule of thumb: Growth only when
  the badge is green AND you'd be comfortable with roughly market-size
  drawdowns; back to Conservative the moment the badge goes red.
- Every plan, `pending_orders.json` and the approvals table are stamped with
  the profile that produced them; `Health_Check.bat` shows the active one.
- Expect Growth ≈ 1.3–1.5× the swing size in BOTH directions — it is a risk
  budget, not extra edge.

## Why the book may propose going to cash (2026-08-21)

The allocation gate changed: a strategy now earns capital only if it beats
**equal-weighting the tradable universe**, with a Newey-West t-statistic above
2.0 — not merely "Sharpe above cash". Momentum's excess over that benchmark is
about −0.3%/yr at t ≈ −0.1, so it allocates **0%** and the target book is
empty until it demonstrates an edge.

What that means day to day:

- **Nothing sells itself.** Closing an existing position with no risk-exit
  reason classifies as a *signal exit* — a **strategy** row, not a protective
  one. It sits in 📡 Live Broker → 🗳 Trade Approvals unticked, and transmits
  only if you tick it. Tick nothing and the book simply stops being added to.
- **🛡 protection still runs automatically** on whatever you hold — stop-loss,
  take-profit, trailing stops, the regime and drawdown brakes are unaffected.
- The allocation table now carries `Excess_vs_Univ_%` and `Excess_t`, and the
  rejection reason names both, so you can see exactly why a strategy is flat.
- **To go back to the old behaviour**, set `require_benchmark_edge=False` in
  `config.ORCHESTRATOR` and rerun the pipeline. That is a deliberate choice to
  fund a strategy that has not beaten its benchmark — not a bug fix.

The honest reading: the system is telling you it has no measured edge right
now. Holding cash is the correct response to that, not a malfunction.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| "Could not connect to IB" in logs | Gateway not running or logged out → relaunch and log in |
| Orders skipped, "cannot place orders" | Same — Gateway down at 15:45; harmless, retries next day |
| Task didn't fire | PC was off, or Windows session not logged in → check Task Scheduler history |
| NAV shows 100,000 not 1,000,000 | Engine using offline fallback → Gateway down |
| Nightly summary says "skipped" | No Anthropic key — optional; `py -3.13 nightly_agent.py --set-key <key>` |
| 2FA prompt reappears midweek | IB forced re-auth (rare midweek) → approve on phone, done |

## Going live (when — and only when — you decide)

Three deliberate edits, no accidents possible:
1. `config.py` → `IB["paper_trading"] = False` (port 4001)
2. `config.py` → `EXECUTION["allow_live_money"] = True`
3. `test_suite.py` → `test_execution_config_never_live_armed` fails on the
   live combo by design; update it consciously.

Until all three are done, real money cannot be touched.
