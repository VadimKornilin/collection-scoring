import json
import sys
from collections import Counter
from statistics import mean

import numpy as np


def summarize(events):
    latency = [e["latency_ms"] for e in events]
    inference = [e["inference_ms"] for e in events if "inference_ms" in e]
    return dict(
        requests=len(events),
        mean_ms=mean(latency) if latency else None,
        p95_ms=float(np.percentile(latency, 95)) if latency else None,
        error_rate=mean(e["status"] >= 400 for e in events) if events else None,
        statuses=Counter(e["status"] for e in events),
        predictions=Counter(e["prediction"] for e in events if "prediction" in e),
        mean_inference_ms=mean(inference) if inference else None,
        max_bytes=max((e["input_bytes"] for e in events), default=0),
    )


if __name__ == "__main__":
    events = []
    for line in sys.stdin:
        if line.startswith("{"):
            row = json.loads(line)
            if "request_id" in row:
                events.append(row)
    print(json.dumps(summarize(events), indent=2))
