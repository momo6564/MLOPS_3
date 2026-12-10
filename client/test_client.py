"""Verify the live PropVal HTTP API and print the endpoint verification matrix."""

import argparse
from time import perf_counter

import httpx

SAMPLE = {
    "MedInc": 8.3252, "HouseAge": 41.0, "AveRooms": 6.9841, "AveBedrms": 1.0238,
    "Population": 322.0, "AveOccup": 2.5556, "Latitude": 37.88, "Longitude": -122.23,
}
RECORDS = [
    SAMPLE,
    {**SAMPLE, "MedInc": 4.61, "HouseAge": 32.0, "Latitude": 34.05, "Longitude": -118.25},
    {**SAMPLE, "MedInc": 3.17, "HouseAge": 19.0, "Latitude": 36.74, "Longitude": -119.79},
]


def verify(base_url: str, inference_source: str) -> int:
    results = []
    with httpx.Client(base_url=base_url, timeout=75) as client:
        def check(method, path, label, expected, validate=None, **request):
            start = perf_counter()
            actual = "-"
            try:
                response = client.request(method, path, **request)
                actual = response.status_code
                assert actual == expected, response.text[:250]
                body = response.json()
                if validate:
                    assert validate(body), str(body)[:250]
                verdict = "PASS"
            except (httpx.HTTPError, ValueError, AssertionError, KeyError, TypeError) as exc:
                body = None
                verdict = f"FAIL {exc}"
            latency = (perf_counter() - start) * 1000
            results.append((method, path, label, expected, actual, latency, verdict))
            return body

        health = check("GET", "/health", "Readiness", 200, lambda b: b["status"] == "ok" and b["model_loaded"] is True)
        version = health["model_version"] if health else None
        check("GET", "/model/info", "Champion metadata", 200, lambda b: (
            b["feature_names"] == list(SAMPLE)
            and b["model_version"] == version
            and {"model_family", "rmse", "mae", "r2", "promoted_at"} <= b.keys()
        ))
        before = check("GET", "/stats", "Initial serving metrics", 200, lambda b: "batch_stats" in b)
        for index, record in enumerate(RECORDS, start=1):
            check("POST", "/predict", f"Valid record {index}", 200, lambda b: (
                b.keys() == {"predicted_median_value", "model_version", "latency_ms", "inference_source"}
                and isinstance(b["predicted_median_value"], (int, float))
                and b["model_version"] == version
                and b["inference_source"] == inference_source
                and b["latency_ms"] >= 0
            ), json=record)
        check("POST", "/predict", "MedInc is zero", 422, lambda b: bool(b["detail"]), json={**SAMPLE, "MedInc": 0})
        check("POST", "/predict/batch", "Three valid records", 200, lambda b: (
            len(b["predictions"]) == b["summary"]["count"] == 3
            and b["summary"]["min"] == min(b["predictions"])
            and b["summary"]["max"] == max(b["predictions"])
            and b["summary"]["mean"] == round(sum(b["predictions"]) / 3, 4)
            and b["model_version"] == version
            and b["inference_source"] == inference_source
        ), json={"records": RECORDS})
        initial = before.get("total_predictions_served", 0) if before else 0
        check("GET", "/stats", "Audit count and batch summary", 200, lambda b: (
            b["total_predictions_served"] >= initial + 6
            and b["mean_response_latency_ms"] >= 0
            and (b["batch_stats"] is None or b["batch_stats"]["record_count"] > 0)
        ))
        reload_result = check("POST", "/model/reload", "Hot reload", 200, lambda b: (
            b["previous_model_version"] == version and isinstance(b["model_version"], str)
        ))
        check("GET", "/model/info", "Metadata after reload", 200, lambda b: (
            reload_result and b["model_version"] == reload_result["model_version"]
        ))

    print(f"{'Method':<7} {'Endpoint':<17} {'Test':<30} {'Expected':>8} {'Actual':>7} {'ms':>9}  Result")
    for method, path, label, expected, actual, latency, verdict in results:
        print(f"{method:<7} {path:<17} {label:<30} {expected:>8} {actual:>7} {latency:>9.2f}  {verdict}")
    passed = sum(result[-1] == "PASS" for result in results)
    print(f"\n{passed}/{len(results)} checks passed against {base_url}")
    return int(passed != len(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--inference-source", choices=["local", "sagemaker"], default="local")
    args = parser.parse_args()
    raise SystemExit(verify(args.base_url, args.inference_source))
