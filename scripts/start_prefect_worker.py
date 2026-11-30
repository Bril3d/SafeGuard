"""Bootstrap Prefect pool, deploy flows, run baseline check, and start worker."""

from __future__ import annotations

import os
import subprocess
import time
import urllib.request


def _wait_for_prefect_api(api_url: str, timeout_s: int = 60) -> None:
    health_url = f"{api_url.rstrip('/')}/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=3) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(2)
    raise RuntimeError(f"Prefect API did not become healthy at {health_url}")


def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=check, text=True)


def main() -> None:
    api_url = os.getenv("PREFECT_API_URL", "http://prefect:4200/api")
    _wait_for_prefect_api(api_url)

    _run(
        [
            "prefect",
            "--no-prompt",
            "work-pool",
            "create",
            "safeguard-pool",
            "--type",
            "process",
            "--overwrite",
        ]
    )
    _run(["prefect", "--no-prompt", "deploy", "--all"])

    # Trigger baseline monitoring run on startup so Prefect UI displays history.
    _run(
        [
            "prefect",
            "--no-prompt",
            "deployment",
            "run",
            "safeguard_monitoring_drift_flow/safeguard-monitoring-periodic",
        ],
        check=False,
    )

    os.execvp(
        "prefect",
        ["prefect", "--no-prompt", "worker", "start", "--pool", "safeguard-pool"],
    )


if __name__ == "__main__":
    main()
