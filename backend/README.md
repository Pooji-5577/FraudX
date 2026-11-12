# FraudLens backend

The backend contains the FastAPI application, model pipeline, payment-enforcement implementation, IEEE-CIS data loader, trained model, and evaluation artifacts.

The model is a hackathon prototype trained on the public IEEE-CIS Fraud Detection dataset and evaluated on its newest 30% of transactions. Its metrics describe that dataset, not production accuracy, and it is not connected to live Razorpay fraud prevention or automatic payment decisions.

From the repository root:

```bash
pip install -r backend/requirements.txt
python -m uvicorn backend.api.main:app --host 0.0.0.0 --port 8000
```

Health check: <http://localhost:8000/health>

`POST /datasets/score` runs the trained model on an uploaded IEEE-CIS-format transaction dataset (required: `transaction_id`, `amount`, `card1`, and `timestamp` or `TransactionDT`; every other IEEE-CIS column is optional and improves accuracy) and
returns scores, decisions, reasons, and dataset-level signal influence. It also tries to
store the parsed rows and outputs in Supabase. If Supabase migrations are not applied yet,
the response still includes model results with `storage_status: "unavailable"`.

Batch results also include the reviewer-facing parameters `velocity`, `ip_billing`,
`device`, `amount_deviation`, `hour`, `status`, and optional `actual` labels. These
values are produced or normalized by the backend and are persisted with uploaded rows;
`actual` is only populated when the upload contains a ground-truth label. IEEE-CIS has no IP
geolocation, so `ip_billing` is `Not available`, and `device` is `Unknown` unless `DeviceInfo` is supplied.

API documentation: <http://localhost:8000/docs>

Download `train_transaction.csv` and `train_identity.csv` from the
[Kaggle competition](https://www.kaggle.com/competitions/ieee-fraud-detection/data) into
`backend/data/ieee/`, then retrain the model and regenerate the global SHAP artifact:

```bash
python -m backend.src.train
python -m backend.src.global_importance
```

Razorpay enforcement is restricted to Test Mode and requires explicit human actions from the reviewer interface.
