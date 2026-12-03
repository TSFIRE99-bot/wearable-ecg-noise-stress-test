"""Check that the browser demo reproduces the Python pipeline on every recording and noise condition it offers.

    python scripts/test_demo.py [URL]      (needs playwright; serves docs/ locally when no URL is given)
"""
import functools
import http.server
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

DOCS = Path(__file__).resolve().parents[1] / "docs"

CHECK = """async () => {
  const { demo, weights } = await loadDemo("assets/");
  let n = 0, beats = 0, rule = 0, cnn = 0, answers = 0, ms = 0;
  for (const rec of demo.records) for (const [key, ref] of Object.entries(rec.ref)) {
    const [noise, snr] = key === "clean" ? [null, null] : [key.split("_")[0], Number(key.split("_")[1])];
    const x = corrupt(rec, noise, snr), peaks = findBeats(x, demo);
    const t = performance.now(), c = cnnProbability(x, demo, weights); ms += performance.now() - t;
    const r = ruleProbability(peaks, demo);
    n++;
    if (JSON.stringify(peaks) !== JSON.stringify(ref.peaks)) beats++;
    rule = Math.max(rule, Math.abs(r - ref.rule));
    cnn = Math.max(cnn, Math.abs(c - ref.cnn));
    if ((r >= demo.calibration.rule.threshold) !== (ref.rule >= demo.calibration.rule.threshold)) answers++;
    if ((c >= demo.calibration.cnn.threshold) !== (ref.cnn >= demo.calibration.cnn.threshold)) answers++;
  }
  return { n, beats, rule, cnn, answers, ms: ms / n };
}"""


def main():
    url = sys.argv[1] if len(sys.argv) > 1 else None
    if url is None:
        class Quiet(http.server.SimpleHTTPRequestHandler):
            def log_message(self, *a):
                pass
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(DOCS)))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{srv.server_port}/demo/"
    with sync_playwright() as p:
        page = p.chromium.launch().new_page()
        page.goto(url)
        r = page.evaluate(CHECK)
    print(f"{r['n']} conditions: {r['beats']} with different beats, {r['answers']} different answers, "
          f"largest probability difference rule {r['rule']:.1e} cnn {r['cnn']:.1e}, CNN {r['ms']:.0f} ms per recording")
    assert r["n"] == 228 and r["beats"] == 0 and r["answers"] == 0 and r["rule"] < 1e-5 and r["cnn"] < 1e-4


if __name__ == "__main__":
    main()
