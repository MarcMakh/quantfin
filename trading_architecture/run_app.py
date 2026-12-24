"""
run_app.py
==========
Desktop-app launcher: opens the dashboard in a NATIVE DESKTOP WINDOW.

Fast by default: opens on the existing pipeline_cache.pkl (the nightly agent
rebuilds it every evening), so the window appears in seconds. The pipeline
only runs when the cache is missing or you explicitly ask for a rebuild.

    python run_app.py              # open the app (fast, uses the cache)
    python run_app.py --refresh    # rebuild the pipeline first (a few minutes)
    python run_app.py --no-window  # plain localhost in the browser (escape hatch)
    (--app-only is accepted as a legacy no-op — it is the default behaviour now)

Window backend (best → fallback, chosen automatically):
    1. pywebview  — true native window via Windows' built-in WebView2 runtime
                    (no browser chrome at all).  `pip install pywebview`
    2. Edge/Chrome --app mode — a chromeless app-style window (no tabs/URL bar).
                    Works out of the box; looks like an app.
    3. default browser — last resort.

The Streamlit server runs headless in the background and is shut down when the
window closes.
"""

import sys, os, time, socket, shutil, subprocess, urllib.request

PORT = 8501
URL  = f"http://localhost:{PORT}"


def _port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _wait_until_up(timeout: float = 90) -> bool:
    start = time.time()
    while time.time() - start < timeout:
        try:
            urllib.request.urlopen(URL, timeout=1)
            return True
        except Exception:
            if _port_open(PORT):
                return True
            time.sleep(0.4)
    return False


def _start_streamlit() -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "dashboard.py",
         "--server.port", str(PORT), "--server.headless", "true",
         "--browser.gatherUsageStats", "false"],
    )


def _open_window() -> None:
    # 1) native window
    try:
        import webview
        webview.create_window("Quant Trading System", URL, width=1500, height=950)
        webview.start()          # blocks until the window is closed
        return
    except ImportError:
        print("  (pywebview not installed — using a chromeless Edge/Chrome window;")
        print("   `pip install pywebview` for a true native window.)")
    except Exception as e:
        print(f"  pywebview failed ({e}) — falling back to a browser app window.")

    # 2) chromeless app-mode window
    for exe in ("msedge", "chrome", "chromium"):
        path = shutil.which(exe)
        if path:
            subprocess.Popen([path, f"--app={URL}", "--new-window"]).wait()
            return

    # 3) default browser
    import webbrowser
    webbrowser.open(URL)
    print("  Opened in the default browser. Close it, then press Enter here to stop.")
    try:
        input()
    except EOFError:
        pass


def main(argv) -> int:
    here = os.path.dirname(os.path.abspath(__file__)) or "."
    os.chdir(here)
    args = argv[1:]

    # Fast by default: the nightly agent keeps pipeline_cache.pkl fresh, so
    # rebuilding on every launch is redundant. Pipeline runs only when the
    # cache is missing or --refresh is passed.
    want_refresh = "--refresh" in args or "--pipeline" in args
    have_cache   = os.path.exists("pipeline_cache.pkl")
    if want_refresh or not have_cache:
        reason = ("--refresh requested" if want_refresh
                  else "no pipeline_cache.pkl yet — first-time build")
        print(f"  Running pipeline ({reason}; takes a few minutes)...")
        import main as M
        M.main()
    else:
        import datetime
        mins = int((datetime.datetime.now()
                    - datetime.datetime.fromtimestamp(
                        os.path.getmtime("pipeline_cache.pkl"))
                    ).total_seconds() // 60)
        age = (f"{mins // 1440}d" if mins >= 1440
               else f"{mins // 60}h" if mins >= 60 else f"{mins}m")
        print(f"  Opening on the existing cache (built {age} ago — the nightly")
        print("  agent refreshes it each evening; use --refresh to rebuild now).")

    if not os.path.exists("pipeline_cache.pkl"):
        print("  No pipeline_cache.pkl found — pipeline must have failed above.")
        return 1

    if "--no-window" in args:
        os.execv(sys.executable, [sys.executable, "-m", "streamlit", "run",
                                  "dashboard.py", "--server.port", str(PORT)])
        return 0

    print("  Starting dashboard server...")
    proc = _start_streamlit()
    try:
        if not _wait_until_up():
            print("  Dashboard server did not come up in time.")
            return 1
        print(f"  Opening app window → {URL}")
        _open_window()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
