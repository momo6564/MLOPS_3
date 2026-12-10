"""Forward validated Function URL requests to the EC2 valuation API."""

import base64
import json
import logging
import os
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

FEATURE_NAMES = {
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
}
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def reply(status, body):
    return {
        "statusCode": status, "headers": {"content-type": "application/json"},
        "body": json.dumps(body),
    }


def lambda_handler(event, context):
    try:
        body = event.get("body")
        if event.get("isBase64Encoded"):
            body = base64.b64decode(body, validate=True)
        payload = json.loads(body)
        if not isinstance(payload, dict):
            return reply(400, {"error": "Request body must be a JSON object"})
    except (TypeError, ValueError):
        return reply(400, {"error": "Request body must contain valid JSON"})

    missing = sorted(FEATURE_NAMES - payload.keys())
    if missing:
        return reply(400, {"error": "Required housing features are missing", "missing": missing})

    target = os.getenv("EC2_API_URL")
    if not target:
        logger.error("EC2_API_URL is missing")
        return reply(503, {"error": "Prediction proxy is unavailable"})
    request = Request(
        f"{target.rstrip('/')}/predict", data=json.dumps(payload).encode(),
        method="POST", headers={"Content-Type": "application/json"},
    )
    start = perf_counter()
    try:
        try:
            with urlopen(request, timeout=65) as upstream:
                status, result = upstream.status, json.load(upstream)
        except HTTPError as exc:
            with exc:
                status, result = exc.code, json.load(exc)
    except (URLError, TimeoutError, ValueError) as exc:
        elapsed = round((perf_counter() - start) * 1000, 2)
        logger.warning("Upstream failure status=502 latency_ms=%.2f error=%s", elapsed, type(exc).__name__)
        return reply(502, {"error": "Upstream prediction service unavailable", "proxy_latency_ms": elapsed})

    elapsed = round((perf_counter() - start) * 1000, 2)
    logger.info("Prediction response status=%d latency_ms=%.2f", status, elapsed)
    return reply(status, {**result, "proxy_latency_ms": elapsed})
