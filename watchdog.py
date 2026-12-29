"""GitHub Actions recovery: no AI, no execution of log content."""
import datetime as dt
import json
import os
import re
import subprocess
import sys
from pathlib import Path

UTC = dt.timezone.utc
REPO = os.environ.get("GITHUB_REPOSITORY", "")
WORKFLOW = "update.yml"
TRANSIENT = re.compile(r"Transient recovery exhausted|temporary failure|timed?\s*out|timeouterror|"
    r"connection reset|connectionrefusederror|remote end closed|remotedisconnected|"
    r"HTTP Error (?:429|50[0234])\b|(?:502|503|504) (?:bad gateway|service unavailable|gateway timeout)|"
    r"\[rejected\].*(?:fetch first|non-fast-forward)|failed to connect|"
    r"503 Service Unavailable|TLS handshake timeout", re.I)

def gh(*args):
    return subprocess.run(["gh", *args], text=True, capture_output=True, timeout=90)

def get_runs():
    r = gh("api", f"repos/{REPO}/actions/workflows/{WORKFLOW}/runs?branch=main&per_page=15")
    if r.returncode:
        raise RuntimeError("Unable to read workflow runs")
    return json.loads(r.stdout)["workflow_runs"]

def age_minutes(run, now):
    t = dt.datetime.fromisoformat(run["created_at"].replace("Z", "+00:00"))
    return (now - t).total_seconds() / 60

def decide(event, payload, runs, now, failed_log=""):
    if any(r["status"] != "completed" for r in runs):
        return "skip", "predictor already queued or running"
    latest = runs[0] if runs else None
    if event == "workflow_run":
        origin = payload.get("workflow_run", {})
        if origin.get("conclusion") != "failure" or origin.get("head_branch") != "main":
            return "skip", "not a main branch failure"
        if not latest or latest["id"] != origin.get("id"):
            return "skip", "newer run already exists"
        if origin.get("event") == "workflow_dispatch":
            return "skip", "manual or recovery run: no recursive retry"
        if age_minutes(latest, now) > 120:
            return "skip", "old incident"
        if not TRANSIENT.search(failed_log):
            return "skip", "unclassified failure: requires diagnosis"
        return "dispatch", "transient failure; fresh main branch"
    if latest and latest.get("conclusion") == "failure":
        return "skip", "latest failure already reported; avoid recurring blind retries"
    if not latest or age_minutes(latest, now) > 90:
        return "dispatch", "scheduled predictor absent for over 90 minutes"
    return "skip", "recent run exists"

def main():
    if REPO != "lebby84/serie-a-predictor":
        raise RuntimeError("Unexpected repository")
    now = dt.datetime.now(UTC)
    event = os.environ["GITHUB_EVENT_NAME"]
    payload = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    runs = get_runs()
    log = ""
    if event == "workflow_run":
        origin = payload.get("workflow_run", {})
        if origin.get("conclusion") == "failure" and origin.get("event") != "workflow_dispatch":
            rid = origin.get("id")
            if isinstance(rid, int):
                result = gh("run", "view", str(rid), "--repo", REPO, "--log-failed")
                if result.returncode == 0:
                    log = result.stdout
    action, reason = decide(event, payload, runs, now, log)
    print(f"Watchdog: {reason}")
    if action == "dispatch":
        # Recheck just before dispatch. Never rerun an old commit.
        action, reason = decide(event, payload, get_runs(), now, log)
        if action != "dispatch":
            print(f"Watchdog: {reason}")
            return
        result = gh("workflow", "run", WORKFLOW, "--repo", REPO, "--ref", "main")
        if result.returncode:
            raise RuntimeError("Recovery dispatch was rejected")
        print("Recovery dispatched; see Serie A Predictor workflow")

if __name__ == "__main__":
    main()
