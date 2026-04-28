# OpAmp AI

Neural-net surrogate models for six classic op-amp circuits. Each variant is
trained from a synthetic dataset, exported to ONNX, served by a FastAPI app,
and driven from a single-page HTML simulator with an oscilloscope view.

---

## Variants

| Variant         | Inputs                                  | Ideal output (linear region)         |
| --------------- | --------------------------------------- | ------------------------------------ |
| `inverting`     | `V_in, Rf, Rin, Vcc`                    | `-(Rf/Rin) * V_in`                   |
| `non_inverting` | `V_in, Rf, Rin, Vcc`                    | `(1 + Rf/Rin) * V_in`                |
| `buffer`        | `V_in, Vcc`                             | `V_in`                               |
| `summing`       | `V1, V2, R1, R2, Rf, Vcc`               | `-Rf * (V1/R1 + V2/R2)`              |
| `difference`    | `V1, V2, R1, R2, Rf, Vcc` (matched)     | `(R2/R1) * (V2 - V1)`                |
| `comparator`    | `V_plus, V_minus, Vcc`                  | `+Vcc if V+ > V- else -Vcc`          |

All outputs are clipped at ±Vcc to model rail saturation.

### Test-set quality (50k samples each, 20 epochs)

| Variant         | RMSE (V) | MAE (V) | R²    |
| --------------- | -------- | ------- | ----- |
| `inverting`     | 0.31     | 0.19    | 0.998 |
| `non_inverting` | 0.28     | 0.18    | 0.999 |
| `buffer`        | 0.05     | 0.04    | 0.999 |
| `summing`       | 0.92     | 0.52    | 0.987 |
| `difference`    | 0.30     | 0.18    | 0.999 |
| `comparator`    | 0.70     | 0.28    | 0.996 |

---

## Repo layout

```
op-amp/
├── config.py                  # Variant registry + paths + hyperparams
├── data_generation.py         # Synthesises one CSV per variant
├── main.py                    # Train + evaluate + export every variant
├── Dockerfile                 # Slim image with all ONNX bundles
├── requirements_train.txt     # Full training stack (torch, sklearn, etc.)
├── requirements_deploy.txt    # Inference-only stack (onnxruntime, fastapi)
├── opamp_simulator (1).html   # Standalone UI, talks to the FastAPI server
├── data/                      # {variant}_dataset.csv (generated)
├── outputs/                   # {variant}_model.onnx, _scaler_X.pkl, _scaler_Y.pkl
└── src/
    ├── model.py               # OpAmpNet(input_dim) — small MLP
    ├── dataset.py             # Variant-aware StandardScaler + DataLoaders
    ├── train.py               # Training loop, early stopping, checkpoints
    ├── evaluate.py            # RMSE/MAE/R² + plots
    ├── export_onnx.py         # ONNX export per variant
    ├── inference.py           # CLI predictor with lazy variant cache
    └── api.py                 # FastAPI: /predict, /predict/batch, /variants
```

---

## Quick start

```bash
# 1. Install
pip install -r requirements_train.txt        # for training
pip install -r requirements_deploy.txt       # for inference-only

# 2. Generate datasets (data/{variant}_dataset.csv)
python data_generation.py

# 3. Train + evaluate + export every variant
python main.py

# 3a. Or train just one or two
python main.py inverting buffer

# 4. Serve
uvicorn src.api:app --host 127.0.0.1 --port 8080

# 5. Open opamp_simulator (1).html in a browser and click RUN
```

The HTML simulator targets `http://127.0.0.1:8080` by default — change the
`API` constant at the top of the script if you serve elsewhere.

---

## API

### `GET /variants`
Lists every loaded variant and the input fields it expects.

```json
{
  "inverting":     { "inputs": ["V_in","Rf","Rin","Vcc"], "loaded": true },
  "summing":       { "inputs": ["V1","V2","R1","R2","Rf","Vcc"], "loaded": true },
  ...
}
```

### `POST /predict`
```json
{
  "variant": "inverting",
  "params":  { "V_in": 1.0, "Rf": 10000, "Rin": 2000, "Vcc": 12.0 }
}
```
Response:
```json
{
  "variant":   "inverting",
  "V_out":     -4.7284,
  "gain":      -5.0,
  "saturated": false,
  "message":   "Normal operation"
}
```

### `POST /predict/batch`
```json
{
  "variant": "inverting",
  "items":   [
    { "V_in": 1.0, "Rf": 10000, "Rin": 2000, "Vcc": 12.0 },
    { "V_in": 2.5, "Rf": 100000, "Rin": 10000, "Vcc": 12.0 }
  ]
}
```

### `GET /health`
Returns the list of variants that loaded successfully at startup.

---

## Programmatic inference

```python
from src.inference import OpAmpPredictor

p = OpAmpPredictor()
p.predict("inverting",     V_in=1.0, Rf=10e3, Rin=2e3, Vcc=12.0)        # -4.73 V
p.predict("non_inverting", V_in=1.0, Rf=10e3, Rin=2e3, Vcc=12.0)        # +5.54 V
p.predict("buffer",        V_in=2.5, Vcc=12.0)                          # +2.49 V
p.predict("summing",       V1=0.5, V2=1.0, R1=10e3, R2=10e3, Rf=20e3, Vcc=12.0)
p.predict("difference",    V1=0.5, V2=1.5, R1=10e3, R2=20e3, Rf=20e3, Vcc=12.0)
p.predict("comparator",    V_plus=1.2, V_minus=0.8, Vcc=12.0)           # +12 V
```

ONNX sessions are loaded lazily and cached per variant.

---

## Docker

```bash
docker build -t opamp-ai .
docker run -p 8080:8000 opamp-ai
```

The image bundles every `outputs/*_model.onnx` and `outputs/*_scaler_*.pkl`,
so you must run `python main.py` (or copy in the artifacts) before building.

---

## Model architecture

Each variant uses an `OpAmpNet(input_dim)`:

```
Linear(input_dim, h)  ->  ReLU
Linear(h, h)          ->  ReLU
Linear(h, 1)
```

with `h = max(64, 8 * input_dim)`. The underlying physics is near-linear with
saturation, so two hidden layers are enough — and keeping the net small makes
ONNX export tiny (~9 KB per variant).

---

## Adding a new variant

1. Add an entry to `Config.VARIANTS` in [config.py](config.py) with the input
   field names and target column.
2. Add a generator function to [data_generation.py](data_generation.py) and
   register it in `GENERATORS`.
3. (Optional) Extend `derived()` in [src/api.py](src/api.py) so the response
   reports a meaningful gain for it.
4. (Optional) Add a UI block to `VARIANTS` and an SVG to `SVGS` in
   [opamp_simulator (1).html](opamp_simulator%20(1).html).
5. `python data_generation.py && python main.py <new_variant>` to train.

---

## Configuration knobs (`config.py`)

| Field          | Default       | Meaning                                     |
| -------------- | ------------- | ------------------------------------------- |
| `N_SAMPLES`    | 50_000        | Rows per variant                            |
| `R_RANGE`      | (1k, 100k)    | Generic resistor sweep (Ω)                  |
| `RIN_RANGE`    | (1k, 20k)     | Input-side resistor sweep (Ω)               |
| `VCC_RANGE`    | (5, 15)       | Supply voltage sweep (V)                    |
| `AMP_RANGE`    | (0.5, 5)      | Signal amplitude sweep (V)                  |
| `FREQS`        | [50,100,…500] | Sample frequencies for the sinusoidal input |
| `NOISE_STD`    | 0.04          | Output Gaussian noise stddev                |
| `EPOCHS`       | 20            | Training epochs                             |
| `BATCH_SIZE`   | 256           |                                             |
| `LR`           | 1e-3          | AdamW learning rate                         |
| `PATIENCE`     | 10            | Early-stopping patience                     |
