#!/usr/bin/env python3
"""Start the val6b LOO fold after the val44 training notebook completes."""

from __future__ import annotations

import subprocess
import time

from kagglesdk import KaggleClient
from kagglesdk.kernels.types.kernels_api_service import ApiCreateKernelSessionRequest
from kaggle.api.kaggle_api_extended import KaggleApi

OWNER = "g1en114"
VAL44 = "biohub-loo-train-val44"
VAL6B = "biohub-loo-train-val6b"
POLL_SECONDS = 300


def log(message: str) -> None:
    print(f"{time.strftime('%F %T')} {message}", flush=True)


def status() -> str:
    proc = subprocess.run(
        ["/home/martis/.local/bin/kaggle", "kernels", "status", f"{OWNER}/{VAL44}"],
        check=False,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def start_val6b() -> None:
    api = KaggleApi()
    api.authenticate()
    push_resp = api.kernels_push("/mnt/e/cell/kaggle_train/biohub-loo-train-val6b", acc="NvidiaTeslaT4")
    log(f"pushed val6b: {push_resp.to_dict()}")
    client = KaggleClient()
    req = ApiCreateKernelSessionRequest()
    req.slug = f"{OWNER}/{VAL6B}"
    req.language = "python"
    req.kernel_type = "notebook"
    req.machine_shape = "NvidiaTeslaT4"
    req.enable_internet = False
    resp = client.kernels.kernels_api_client.create_kernel_session(req)
    log(f"started val6b: {resp.to_dict()}")


def main() -> int:
    log("monitor started")
    while True:
        s = status()
        log(s)
        if "COMPLETE" in s:
            start_val6b()
            return 0
        if "ERROR" in s or "CANCELED" in s or "FAILED" in s:
            log("val44 did not complete; stopping monitor")
            return 1
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    raise SystemExit(main())
