FROM python:3.11-slim

WORKDIR /app

# ── deps (cached unless requirements change) ──────────────────────
COPY requirements_deploy.txt .
RUN pip install --no-cache-dir --timeout=300 --retries=5 -r requirements_deploy.txt

# ── trained artifacts for every variant ───────────────────────────
COPY outputs/*_model.onnx        outputs/
COPY outputs/*_scaler_X.pkl      outputs/
COPY outputs/*_scaler_Y.pkl      outputs/

# ── app code ──────────────────────────────────────────────────────
COPY src/api.py        src/
COPY src/__init__.py   src/
COPY config.py         .

EXPOSE 8000

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
