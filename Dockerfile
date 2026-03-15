FROM python:3.11-slim

WORKDIR /app

# ── Install dependencies first (cached as long as requirements don't change) ──
COPY requirements_deploy.txt .
RUN pip install --no-cache-dir --timeout=300 --retries=5 -r requirements_deploy.txt

# ── Copy app files (changes here won't re-trigger pip install) ──
COPY outputs/opamp_model.onnx       outputs/
COPY outputs/opamp_model.onnx.data  outputs/
COPY outputs/scaler_X.pkl           outputs/
COPY outputs/scaler_y.pkl           outputs/
COPY src/api.py                     src/
COPY src/__init__.py                src/
COPY config.py                      .

EXPOSE 8000

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]