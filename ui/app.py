"""Streamlit frontend for the three-cloud linear regression demo.

This tier contains no model code and no SQL. Training and prediction go
over HTTPS to the FastAPI service on Render; the Run History tab reads
the runs table directly through the Supabase anon key (read-only, RLS).
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Linear Regression Lab", page_icon="📈", layout="wide")


def _secret(name: str, default: str = "") -> str:
    # Environment first (local dev); st.secrets only as fallback so local
    # runs without a secrets.toml don't trigger "No secrets found" warnings.
    if name in os.environ:
        return os.environ[name]
    try:
        return st.secrets[name]
    except Exception:
        return default


API_URL = _secret("API_URL", "http://localhost:8000").rstrip("/")
SUPABASE_URL = _secret("SUPABASE_URL")
SUPABASE_ANON_KEY = _secret("SUPABASE_ANON_KEY")

st.title("Linear Regression Lab")
st.caption(
    "Streamlit Cloud (this page) → FastAPI on Render (the model) → "
    "Supabase Postgres (datasets, runs, predictions)."
)

tab_concepts, tab_train, tab_predict, tab_history, tab_card = st.tabs(
    ["Concepts", "Train", "Predict", "Run History", "Model Card"]
)

# ------------------------------------------------------------------ Concepts
with tab_concepts:
    st.header("How gradient descent fits a line")
    st.markdown(
        "The model is a straight line with two parameters, a weight $w$ "
        "and a bias $b$:"
    )
    st.latex(r"\hat{y} = w x + b")
    st.markdown(
        "Training minimises the mean squared error between predictions "
        "and the data:"
    )
    st.latex(r"L(w, b) = \frac{1}{N} \sum_{i=1}^{N} (w x_i + b - y_i)^2")
    st.markdown(
        "Gradient descent repeatedly nudges $w$ and $b$ downhill, with the "
        "learning rate $\\eta$ controlling the step size:"
    )
    st.latex(
        r"w \leftarrow w - \eta \frac{\partial L}{\partial w}, \qquad "
        r"b \leftarrow b - \eta \frac{\partial L}{\partial b}"
    )
    st.markdown(
        "The gradients come from the **chain rule**. Writing the per-point "
        "error as $e_i = \\hat{y}_i - y_i$ and the loss as "
        "$L = \\frac{1}{N}\\sum e_i^2$:"
    )
    st.latex(
        r"\frac{\partial L}{\partial w} "
        r"= \frac{\partial L}{\partial e_i} \cdot "
        r"\frac{\partial e_i}{\partial \hat{y}_i} \cdot "
        r"\frac{\partial \hat{y}_i}{\partial w} "
        r"= \frac{2}{N} \sum_{i=1}^{N} e_i \cdot 1 \cdot x_i"
    )
    st.latex(
        r"\frac{\partial L}{\partial b} = \frac{2}{N} \sum_{i=1}^{N} e_i"
    )
    st.markdown(
        "A learning rate that is too small converges slowly; one that is too "
        "large overshoots the minimum and the loss **diverges**. The Train "
        "tab lets you watch both happen live."
    )

# --------------------------------------------------------------------- Train
with tab_train:
    st.header("Train a model")

    try:
        datasets = requests.get(f"{API_URL}/datasets", timeout=15).json()
    except Exception as exc:
        datasets = []
        st.error(f"Could not reach the API at {API_URL}: {exc}")

    if datasets:
        labels = {
            f"{d['name']} (slope={d['slope']}, noise={d['noise']}, "
            f"n={d['n_points']})": d["id"]
            for d in datasets
        }
        choice = st.selectbox("Dataset", list(labels.keys()))
        dataset_id = labels[choice]
        dataset = next(d for d in datasets if d["id"] == dataset_id)

        col1, col2, col3 = st.columns(3)
        with col1:
            lr = st.number_input(
                "Learning rate", min_value=1e-5, max_value=10.0,
                value=0.01, format="%.5f",
            )
        with col2:
            batch_size = st.number_input(
                "Batch size", min_value=1, max_value=512, value=32
            )
        with col3:
            epochs = st.number_input(
                "Epochs", min_value=1, max_value=2000, value=100
            )

        with st.expander("Create a new dataset"):
            with st.form("new_dataset"):
                nname = st.text_input("Name", value="experiment")
                nslope = st.number_input("True slope", value=2.5)
                nintercept = st.number_input("True intercept", value=-1.0)
                nnoise = st.number_input("Gaussian noise σ", value=2.0, min_value=0.0)
                nn = st.number_input("Points", value=500, min_value=2, max_value=100000)
                if st.form_submit_button("Create dataset"):
                    r = requests.post(
                        f"{API_URL}/datasets",
                        json={
                            "name": nname, "slope": nslope,
                            "intercept": nintercept, "noise": nnoise,
                            "n_points": int(nn),
                        },
                        timeout=30,
                    )
                    if r.ok:
                        st.success("Dataset created. Reloading…")
                        st.rerun()
                    else:
                        st.error(r.text)

        if st.button("Start training", type="primary"):
            payload = {
                "dataset_id": dataset_id, "lr": float(lr),
                "batch_size": int(batch_size), "epochs": int(epochs),
            }
            result_box: dict = {}

            def _train() -> None:
                try:
                    r = requests.post(f"{API_URL}/train", json=payload, timeout=600)
                    result_box["response"] = r
                except Exception as exc:  # noqa: BLE001
                    result_box["error"] = str(exc)

            worker = threading.Thread(target=_train, daemon=True)
            worker.start()

            status = st.status("Training on the API tier…", expanded=True)
            chart_slot = st.empty()

            # Live loss curve: poll GET /runs (newest first) while the
            # training request is in flight; telemetry is read from Supabase.
            while worker.is_alive():
                time.sleep(1.0)
                try:
                    latest = requests.get(f"{API_URL}/runs", timeout=10).json()
                    if latest:
                        run = latest[0]
                        losses = [v for v in run.get("loss_history", []) if v is not None]
                        if losses:
                            chart_slot.line_chart(
                                pd.DataFrame({"training loss (MSE)": losses}),
                                height=280,
                            )
                except Exception:
                    pass
            worker.join()

            if "error" in result_box:
                status.update(label="Request failed", state="error")
                st.error(result_box["error"])
            else:
                resp = result_box["response"]
                if not resp.ok:
                    status.update(label="Training failed", state="error")
                    st.error(resp.text)
                else:
                    data = resp.json()
                    status.update(
                        label=(
                            "Run diverged"
                            if data["status"] == "diverged"
                            else "Training complete"
                        ),
                        state=(
                            "error" if data["status"] == "diverged" else "complete"
                        ),
                    )
                    chart_slot.empty()
                    # Persist so results survive Streamlit reruns.
                    st.session_state["last_train"] = {
                        "data": data,
                        "params": payload,
                        "dataset": dataset,
                    }
                    st.session_state["last_run_id"] = data["run_id"]

        # Rendered outside the button block: survives reruns and tab switches.
        last = st.session_state.get("last_train")
        if last:
            data, params, dset = last["data"], last["params"], last["dataset"]
            st.subheader("Latest run")
            st.caption(
                f"run `{data['run_id'][:8]}…` · lr={params['lr']} · "
                f"batch={params['batch_size']} · epochs={params['epochs']} · "
                f"dataset `{dset['name']}`"
            )
            try:
                detail = requests.get(
                    f"{API_URL}/runs/{data['run_id']}", timeout=15
                ).json()
                losses = [
                    v for v in detail.get("loss_history", []) if v is not None
                ]
                if losses:
                    st.line_chart(
                        pd.DataFrame({"training loss (MSE)": losses}), height=280
                    )
            except Exception:
                pass

            if data["status"] == "diverged":
                st.error(
                    "The loss blew up before finishing. The learning rate "
                    "is too high for this dataset. Try 0.01."
                )
            else:
                m = data["metrics"]
                c1, c2, c3 = st.columns(3)
                c1.metric("MSE (test)", f"{m['mse']:.4f}")
                c2.metric("MAE (test)", f"{m['mae']:.4f}")
                c3.metric("R² (test)", f"{m['r2']:.4f}")

                w = data["weights"]
                st.markdown(
                    f"Fitted line: `ŷ = {w['weight']:.4f}·x + "
                    f"{w['bias']:.4f}`  ·  true line: "
                    f"`y = {dset['slope']}·x + {dset['intercept']}`"
                )
                # Fitted line overlay vs the true generating line.
                xs = [x / 10.0 for x in range(-100, 101)]
                overlay = pd.DataFrame(
                    {
                        "x": xs,
                        "fitted": [w["weight"] * x + w["bias"] for x in xs],
                        "true line": [
                            dset["slope"] * x + dset["intercept"] for x in xs
                        ],
                    }
                ).set_index("x")
                st.line_chart(overlay, height=280)
    else:
        st.info("No datasets yet. Seed the database or create one above.")

# ------------------------------------------------------------------- Predict
with tab_predict:
    st.header("Predict with the most recent run")
    try:
        all_runs = requests.get(f"{API_URL}/runs", timeout=15).json()
    except Exception as exc:
        all_runs = []
        st.error(f"Could not reach the API: {exc}")

    usable = [r for r in all_runs if r["status"] == "complete"]
    if not usable:
        st.info("No completed runs yet. Train a model first.")
    else:
        newest = usable[0]
        st.caption(
            f"Using run `{newest['id'][:8]}…` "
            f"(lr={newest['lr']}, epochs={newest['epochs']}, "
            f"R²={newest['r2']:.4f})"
        )
        x_val = st.number_input("x", value=5.0)
        if st.button("Predict"):
            r = requests.post(
                f"{API_URL}/predict",
                json={"run_id": newest["id"], "x": [float(x_val)]},
                timeout=30,
            )
            if r.ok:
                yhat = r.json()["yhat"][0]
                st.metric("ŷ", f"{yhat:.4f}")
                st.caption("Logged to the predictions table in Supabase.")
            else:
                st.error(r.text)

# --------------------------------------------------------------- Run History
with tab_history:
    st.header("Run history")
    st.caption(
        "Read-only view, queried straight from Supabase with the anon key "
        "(row level security allows SELECT only)."
    )
    if not SUPABASE_URL or not SUPABASE_ANON_KEY:
        st.warning("SUPABASE_URL / SUPABASE_ANON_KEY secrets are not set.")
    else:
        try:
            # PostgREST query via the anon key; no SQL in this process.
            resp = requests.get(
                f"{SUPABASE_URL}/rest/v1/runs",
                params={
                    "select": "id,dataset_id,lr,batch_size,epochs,mse,mae,r2,status,created_at",
                    "order": "created_at.desc",
                    "limit": "50",
                },
                headers={
                    "apikey": SUPABASE_ANON_KEY,
                    "Authorization": f"Bearer {SUPABASE_ANON_KEY}",
                },
                timeout=15,
            )
            resp.raise_for_status()
            rows = resp.json()
            if rows:
                df = pd.DataFrame(rows)
                st.dataframe(df, use_container_width=True)  # sortable columns
            else:
                st.info("No runs recorded yet.")
        except Exception as exc:
            st.error(f"Supabase query failed: {exc}")

# ---------------------------------------------------------------- Model Card
with tab_card:
    card_path = Path(__file__).resolve().parent.parent / "model_card.md"
    if card_path.exists():
        st.markdown(card_path.read_text())
    else:
        st.warning("model_card.md not found in the repository.")
