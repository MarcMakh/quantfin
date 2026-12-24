"""
night_run.py — manual trigger for the nightly collection (the human's button).

Double-click Night_Run.bat to use it. For evenings when the PC was off at
18:30 (the scheduled slot), or whenever you want fresh data + signals NOW.

Flow
----
1. Check IB Gateway on port 4002.
2. If it's down, offer to launch it (newest C:\\Jts\\ibgateway\\<ver>\\
   ibgateway.exe) and wait while you log in — or continue on cached data.
3. Force-run the nightly agent (refresh data -> full pipeline -> snapshot
   + digest into reports\\nightly\\). Double-clicking IS the run intent, so
   the enabled/disabled toggle is bypassed (--run-now semantics).

`--auto` skips all prompts (no Gateway launch, proceed on whatever data is
available) — used for unattended smoke tests.
"""
import glob
import os
import socket
import subprocess
import sys
import time

PROJECT = os.path.dirname(os.path.abspath(__file__))
PORT    = 4002
GATEWAY_GLOB = r"C:\Jts\ibgateway\*\ibgateway.exe"


def gateway_up(timeout: float = 1.0) -> bool:
    s = socket.socket()
    s.settimeout(timeout)
    try:
        return s.connect_ex(("127.0.0.1", PORT)) == 0
    finally:
        s.close()


def newest_gateway_exe():
    hits = glob.glob(GATEWAY_GLOB)
    return max(hits) if hits else None


def wait_for_login(minutes: int = 10) -> bool:
    """Poll the API port while the user logs into Gateway."""
    print(f"  Waiting for Gateway login (up to {minutes} min — Ctrl+C to stop waiting)...")
    try:
        for elapsed in range(0, minutes * 60, 5):
            if gateway_up():
                print("  [OK] Gateway is up — fresh IB data tonight.")
                return True
            time.sleep(5)
            if elapsed and elapsed % 60 == 0:
                print(f"    ...still waiting ({elapsed // 60} min)")
    except KeyboardInterrupt:
        pass
    print("  Gateway still down — continuing on cached data (that's fine).")
    return False


def main(argv) -> int:
    auto = "--auto" in argv[1:]
    os.chdir(PROJECT)

    print()
    print("  =====================================================")
    print("    QUANTFIN NIGHT RUN  —  fresh data + full pipeline")
    print("  =====================================================")
    print()

    if gateway_up():
        print("  [OK] IB Gateway detected on port 4002 — fresh data will be pulled.")
    else:
        print("  [!] IB Gateway is not running/logged in.")
        print("      Tonight can still run on the cached data — but no fresh bars.")
        exe = newest_gateway_exe()
        if exe and not auto:
            ans = input("\n  Launch IB Gateway now and log in for fresh data? [Y/n] ").strip().lower()
            if ans in ("", "y", "yes"):
                os.startfile(exe)
                print("  Gateway launched — enter your PAPER credentials + 2FA tap.")
                wait_for_login()
        elif not exe and not auto:
            print("      (Gateway executable not found under C:\\Jts\\ibgateway.)")

    print()
    print("  Running nightly collection — data refresh -> pipeline -> digest.")
    print("  This takes a few minutes; the window will report when done.")
    print()
    rc = subprocess.call([sys.executable, "nightly_agent.py", "--run-now"])
    print()
    if rc == 0:
        print("  ✓ Night run complete.")
        print("    Results: reports\\nightly\\    Dashboard: launch_app.bat")
    else:
        print(f"  ✗ Night run exited with code {rc} — see output above / .nightly\\ logs.")
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
