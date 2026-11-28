#!/usr/bin/env python3
"""Playback run in headless Chromium (SwiftShader: CPU only; frame rates are not those of a GPU, the logic is the same).
   python3 test/playback.py <src> [seconds] [extra query, e.g. "memoryBudgetMB=1800&orbit=1"]
   Prints blank frames (must be 0 after "ready"), held frames, waits, memory estimate against the budget, sorts."""
import json, os, subprocess, sys, time
from playwright.sync_api import sync_playwright
ICI = os.path.dirname(os.path.abspath(__file__)); RACINE = os.path.dirname(ICI)
src = sys.argv[1]; secondes = int(sys.argv[2]) if len(sys.argv) > 2 else 20; extra = sys.argv[3] if len(sys.argv) > 3 else ""
port = os.environ.get("PORT", "8772")
serveur = subprocess.Popen([sys.executable, os.path.join(RACINE, "tools/serve.py"), port], cwd=RACINE,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(0.8)
try:
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=os.environ.get("CHROME") or None,
                              args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist",
                                    "--autoplay-policy=no-user-gesture-required"])
        page = b.new_page(viewport={"width": 320, "height": 180})
        err = []
        page.on("pageerror", lambda e: err.append(str(e)))
        page.on("console", lambda m: err.append(m.text) if m.type in ("error", "warning") else None)
        page.goto(f"http://127.0.0.1:{port}/test/playback.html?src={src}&s={secondes}&{extra}")
        page.wait_for_function("window.__result", timeout=(secondes + 240) * 1000, polling=500)
        r = page.evaluate("window.__result")
        r["console"] = err[:6]
        print(json.dumps(r, indent=1, ensure_ascii=False))
        b.close()
finally:
    serveur.terminate()
