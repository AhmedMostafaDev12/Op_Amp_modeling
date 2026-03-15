import numpy as np
import pandas as pd

np.random.seed(42)

# ── Parameters ───────────────────────────────────────────────────
N_total    = 50_000

# ── Random configurations (fully variable) ───────────────────────
Rf_values   = np.random.uniform(1e3,  100e3, N_total)   # 1kΩ   → 100kΩ
Rin_values  = np.random.uniform(1e3,   20e3, N_total)   # 1kΩ   → 20kΩ
Amp_values  = np.random.uniform(0.5,    5.0, N_total)   # 0.5V  → 5V
Freq_values = np.random.choice([50, 100, 200, 500], N_total)
Vcc_values  = np.random.uniform(5.0,   15.0, N_total)   # 5V → 15V ✅

rows = []

for i in range(N_total):
    Rf   = Rf_values[i]
    Rin  = Rin_values[i]
    Vcc  = Vcc_values[i]
    gain = -(Rf / Rin)
    amp  = Amp_values[i]
    freq = Freq_values[i]

    t_sample    = np.random.uniform(0, 1)
    V_in        = amp * np.sin(2 * np.pi * freq * t_sample)

    V_out_ideal = gain * V_in

    noise       = np.random.normal(0, 0.04)
    offset      = np.random.uniform(-0.05, 0.05)
    V_out       = gain * (V_in + offset) + noise

    # Saturation uses the variable Vcc now ✅
    V_out       = np.clip(V_out, -Vcc, Vcc)

    rows.append([V_in, Rf, Rin, Vcc, gain, V_out_ideal, V_out])

# ── Save ──────────────────────────────────────────────────────────
df = pd.DataFrame(rows, columns=[
    'V_in', 'Rf', 'Rin', 'Vcc', 'gain', 'V_out_ideal', 'V_out_real'
])

df.to_csv('opamp_dataset.csv', index=False)
print(f"Saved {len(df)} rows")
print(df.describe().round(3))

#Now your AI model has **4 inputs → 1 output**:
#[V_in, Rf, Rin, Vcc]  →  V_out_real