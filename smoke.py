import json
import sys
import time
from pathlib import Path

import httpx

cases = [json.loads(line) for line in Path("eval/v1.jsonl").read_text().splitlines()]
with httpx.Client(base_url="http://127.0.0.1:8000", timeout=10) as client:
    for _ in range(60):
        try:
            if client.get("/health").status_code == 200:
                break
        except httpx.TransportError:
            pass
        time.sleep(1)
    else:
        sys.exit("API unavailable")
    version = client.get("/version").raise_for_status().json()["model_version"]
    print(
        json.dumps(
            {"health": client.get("/health").status_code, "model_version": version}
        )
    )
    for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 1):
        case = cases[i % len(cases)]
        response = client.post("/predict", json=case["input"])
        if case["category"] == "invalid":
            assert response.status_code == 422
        else:
            y = response.raise_for_status().json()
            assert y["model_version"] == version and 0 <= y["probability"] <= 1
            if i == 0:
                print(json.dumps(y))
