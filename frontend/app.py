import os

import httpx
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")


def call_api(method, endpoint, **kwargs):
    try:
        response = httpx.request(method, f"{API_BASE_URL.rstrip('/')}{endpoint}", timeout=75, **kwargs)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        response = exc.response
        try:
            detail = response.json().get("detail", response.reason_phrase)
        except ValueError:
            detail = response.reason_phrase
        if isinstance(detail, list):
            detail = " | ".join(
                f"{item['loc'][-1]}: {item['msg']}" for item in detail
            )
        st.error(f"HTTP {response.status_code} · {detail}")
    except httpx.RequestError:
        st.error(f"Could not connect to the FastAPI service at {API_BASE_URL}.")
    return None


st.set_page_config(page_title="PropVal Analytics", layout="centered")
st.title("PropVal Analytics")
st.caption("Estimate the median house value for a California census block group.")

with st.form("valuation"):
    st.subheader("Property inputs")
    left, right = st.columns(2)
    features = {
        "MedInc": left.number_input("Median income (MedInc)", value=8.3252, format="%.4f"),
        "HouseAge": right.number_input("Median house age (HouseAge)", value=41.0),
        "AveRooms": left.number_input("Average rooms (AveRooms)", value=6.9841, format="%.4f"),
        "AveBedrms": right.number_input("Average bedrooms (AveBedrms)", value=1.0238, format="%.4f"),
        "Population": left.number_input("Population", value=322.0),
        "AveOccup": right.number_input("Average occupancy (AveOccup)", value=2.5556, format="%.4f"),
        "Latitude": left.number_input("Latitude", value=37.88),
        "Longitude": right.number_input("Longitude", value=-122.23),
    }
    predict = st.form_submit_button("Predict", type="primary")

if predict:
    result = call_api("POST", "/predict", json=features)
    if result:
        st.metric("Predicted median house value", f"${result['predicted_median_value'] * 100_000:,.0f}")
        st.caption(f"Model {result['model_version']} · {result['latency_ms']:.2f} ms · {result['inference_source']}")

st.subheader("Model & batch stats")
reload_col, refresh_col = st.columns(2)
if reload_col.button("Reload Champion Model"):
    result = call_api("POST", "/model/reload")
    if result:
        st.success(f"Reloaded champion {result['previous_model_version']} → {result['model_version']}.")
refresh_col.button("Refresh stats")

info = call_api("GET", "/model/info")
stats = call_api("GET", "/stats")
if info:
    st.write(f"Champion {info['model_version']} · {info['model_family']}")
    st.caption(f"Holdout R² {info['r2']:.4f} · RMSE {info['rmse']:.4f} · MAE {info['mae']:.4f}")
    if info["promoted_at"]:
        st.caption(f"Promoted {info['promoted_at']}")
if stats:
    served, latency, rows = st.columns(3)
    served.metric("Predictions served", stats["total_predictions_served"])
    latency.metric("Mean API latency", f"{stats['mean_response_latency_ms']:.2f} ms")
    batch = stats["batch_stats"]
    if batch:
        rows.metric("Airflow batch rows", f"{batch['record_count']:,}")
        st.caption(
            f"Batch v{batch['model_version']} · mean ${batch['mean_prediction'] * 100_000:,.0f} · "
            f"{batch['extreme_prediction_count']} extreme predictions · {batch['generated_at']}"
        )
    else:
        rows.metric("Airflow batch rows", "Pending")
