"""Bounded recovery and validation for the public Serie A predictor."""
import collections
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
TRANSIENT = re.compile(
    r"temporary failure|timed?\s*out|timeouterror|connection(?:reset|refused|aborted)error|"
    r"connection reset|remote end closed|remotedisconnected|"
    r"HTTP Error (?:429|50[0234])\b|(?:502|503|504) (?:bad gateway|service unavailable|gateway timeout)",
    re.I,
)

def verify_output(path):
    d = json.loads(path.read_text(encoding="utf-8"))
    matches = d.get("matches")
    if not isinstance(matches, list) or len(matches) != 380:
        raise ValueError("calendario incompleto")
    ids = {m["id"] for m in matches}
    if len(ids) != 380:
        raise ValueError("identificativi partita non univoci")
    for m in matches:
        p = m.get("prediction")
        if not p:
            continue
        if m.get("goals") is not None:
            raise ValueError("pronostico su partita conclusa")
        for probs in (p["p"], *p.get("v2_shadow", {}).values()):
            if (not isinstance(probs, list) or len(probs) != 3 or
                not all(isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1 for v in probs)
                or abs(sum(probs) - 1) > 1e-6):
                raise ValueError("probabilità non valide")
    if not isinstance(d.get("archive"), list) or not d.get("updated"):
        raise ValueError("archivio o timestamp mancante")
    if not d.get("fresh") and any(m.get("prediction") for m in matches):
        raise ValueError("previsioni presenti con fonte incompleta")
    return d

def run():
    archive = ROOT / "docs" / "archive.json"
    output = ROOT / "docs" / "data.json"
    original = archive.read_bytes() if archive.exists() else None
    def restore_archive():
        if original is None:
            archive.unlink(missing_ok=True)
        else:
            archive.write_bytes(original)

    for attempt in range(1, 3):
        restore_archive()
        output.unlink(missing_ok=True)
        print(f"Predictor attempt {attempt}/2", flush=True)
        tail = collections.deque(maxlen=150)
        p = subprocess.Popen([sys.executable, "-u", str(ROOT / "predictor.py")],
                             cwd=ROOT, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, errors="replace")
        for line in p.stdout:
            print(line, end="", flush=True)
            tail.append(line)
        rc = p.wait()
        if rc:
            retry = bool(TRANSIENT.search("".join(tail)))
        else:
            try:
                payload = verify_output(output)
            except (OSError, ValueError, KeyError, TypeError) as e:
                print(f"Output validation failed: {type(e).__name__}", flush=True)
                restore_archive()
                return 1
            if payload.get("api") is True or not os.environ.get("FOOTBALL_DATA_TOKEN"):
                print("Output validation passed", flush=True)
                return 0
            print("Primary API unavailable; refusing to publish fallback as current", flush=True)
            retry = True

        restore_archive()
        if not retry:
            print("Permanent or unclassified failure; no blind retry", flush=True)
            return 1
        if attempt < 2:
            time.sleep(30)
    print("Transient recovery exhausted", flush=True)
    return 1

if __name__ == "__main__":
    sys.exit(run())
