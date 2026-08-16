#!/usr/bin/env python3
"""Wait for the exp034 T4 v5 notebook and submit it when it has output.

This is intentionally a small operational script, not part of the model
pipeline. It polls the Kaggle kernel status, checks the output bundle for
``submission.csv``, and creates the code-competition submission once.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time

import requests
import urllib3

from kagglesdk import KaggleClient
from kagglesdk.kaggle_env import get_access_token_from_env
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

urllib3.disable_warnings()

OWNER = "g1en114"
KERNEL = "biohub-exp034-submit"
COMPETITION = "biohub-cell-tracking-during-development"
VERSION = 5
OUTPUT_FILE = "submission.csv"
SUBMIT_MESSAGE = "exp034 T4 v5"
POLL_SECONDS = 60


def log(message: str) -> None:
    print(f"{time.strftime('%F %T')} {message}", flush=True)


def kernel_status() -> str:
    proc = subprocess.run(
        ["/home/martis/.local/bin/kaggle", "kernels", "status", f"{OWNER}/{KERNEL}"],
        check=False,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def has_submission_csv() -> bool:
    client = KaggleClient()
    req = ApiListKernelSessionOutputRequest()
    req.user_name = OWNER
    req.kernel_slug = KERNEL
    req.page_size = 200
    resp = client.kernels.kernels_api_client.list_kernel_session_output(req)
    return any((file.file_name or "") == OUTPUT_FILE for file in resp.files or [])


def submit_v5() -> dict:
    token, _ = get_access_token_from_env()
    if not token:
        raise RuntimeError("No Kaggle API token available")

    response = requests.post(
        "https://api.kaggle.com/v1/competitions.CompetitionApiService/CreateCodeSubmission",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "competitionName": COMPETITION,
            "kernelOwner": OWNER,
            "kernelSlug": KERNEL,
            "kernelVersion": VERSION,
            "fileName": OUTPUT_FILE,
            "submissionDescription": SUBMIT_MESSAGE,
        },
        timeout=60,
        verify=False,
    )
    return {"status_code": response.status_code, "body": response.text}


def main() -> int:
    log("monitor started for v5")
    while True:
        status = kernel_status()
        log(status)
        if "COMPLETE" in status:
            log("kernel complete; checking output")
            if not has_submission_csv():
                log("submission.csv not found in output")
                return 2
            result = submit_v5()
            log(f"submit response: {json.dumps(result)}")
            return 0 if result["status_code"] < 400 else 3
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    raise SystemExit(main())
