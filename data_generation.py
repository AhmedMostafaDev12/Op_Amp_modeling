"""Generate a synthetic dataset for every op-amp variant.

Each variant gets its own CSV at data/{variant}_dataset.csv with the
columns declared in Config.VARIANTS[variant].
"""
import os
import numpy as np
import pandas as pd
from config import Config

cfg = Config()
np.random.seed(cfg.SEED)

N        = cfg.N_SAMPLES
NOISE    = cfg.NOISE_STD
OFF_LO, OFF_HI = cfg.OFFSET_RANGE


def _signal(amp_lo=cfg.AMP_RANGE[0], amp_hi=cfg.AMP_RANGE[1]):
    """Random sinusoidal sample at a random time + frequency."""
    amp  = np.random.uniform(amp_lo, amp_hi, N)
    freq = np.random.choice(cfg.FREQS, N)
    t    = np.random.uniform(0, 1, N)
    return amp * np.sin(2 * np.pi * freq * t)


def _saturate(v, vcc):
    return np.clip(v, -vcc, vcc)


def gen_inverting():
    Rf  = np.random.uniform(*cfg.R_RANGE,   N)
    Rin = np.random.uniform(*cfg.RIN_RANGE, N)
    Vcc = np.random.uniform(*cfg.VCC_RANGE, N)
    Vin = _signal()
    gain = -(Rf / Rin)
    noise  = np.random.normal(0, NOISE, N)
    offset = np.random.uniform(OFF_LO, OFF_HI, N)
    Vout = _saturate(gain * (Vin + offset) + noise, Vcc)
    return pd.DataFrame({'V_in': Vin, 'Rf': Rf, 'Rin': Rin, 'Vcc': Vcc, 'V_out': Vout})


def gen_non_inverting():
    Rf  = np.random.uniform(*cfg.R_RANGE,   N)
    Rin = np.random.uniform(*cfg.RIN_RANGE, N)
    Vcc = np.random.uniform(*cfg.VCC_RANGE, N)
    Vin = _signal()
    gain = 1.0 + (Rf / Rin)
    noise  = np.random.normal(0, NOISE, N)
    offset = np.random.uniform(OFF_LO, OFF_HI, N)
    Vout = _saturate(gain * (Vin + offset) + noise, Vcc)
    return pd.DataFrame({'V_in': Vin, 'Rf': Rf, 'Rin': Rin, 'Vcc': Vcc, 'V_out': Vout})


def gen_buffer():
    Vcc = np.random.uniform(*cfg.VCC_RANGE, N)
    Vin = _signal()
    noise  = np.random.normal(0, NOISE, N)
    offset = np.random.uniform(OFF_LO, OFF_HI, N)
    Vout = _saturate(Vin + offset + noise, Vcc)
    return pd.DataFrame({'V_in': Vin, 'Vcc': Vcc, 'V_out': Vout})


def gen_summing():
    R1  = np.random.uniform(*cfg.RIN_RANGE, N)
    R2  = np.random.uniform(*cfg.RIN_RANGE, N)
    Rf  = np.random.uniform(*cfg.R_RANGE,   N)
    Vcc = np.random.uniform(*cfg.VCC_RANGE, N)
    V1  = _signal()
    V2  = _signal()
    noise = np.random.normal(0, NOISE, N)
    Vout = _saturate(-Rf * (V1 / R1 + V2 / R2) + noise, Vcc)
    return pd.DataFrame({'V1': V1, 'V2': V2, 'R1': R1, 'R2': R2,
                         'Rf': Rf, 'Vcc': Vcc, 'V_out': Vout})


def gen_difference():
    # Matched difference amplifier: R3=R1, R4=R2 -> Vout = (R2/R1)*(V2-V1)
    R1  = np.random.uniform(*cfg.RIN_RANGE, N)
    R2  = np.random.uniform(*cfg.R_RANGE,   N)
    Rf  = R2.copy()                                 # carried for parity with summing schema
    Vcc = np.random.uniform(*cfg.VCC_RANGE, N)
    V1  = _signal()
    V2  = _signal()
    noise = np.random.normal(0, NOISE, N)
    Vout = _saturate((R2 / R1) * (V2 - V1) + noise, Vcc)
    return pd.DataFrame({'V1': V1, 'V2': V2, 'R1': R1, 'R2': R2,
                         'Rf': Rf, 'Vcc': Vcc, 'V_out': Vout})


def gen_comparator():
    Vcc    = np.random.uniform(*cfg.VCC_RANGE, N)
    V_plus  = _signal(amp_lo=0.5, amp_hi=cfg.VCC_RANGE[1])
    V_minus = _signal(amp_lo=0.5, amp_hi=cfg.VCC_RANGE[1])
    # Soft step around 0 to make output learnable rather than discontinuous
    diff = V_plus - V_minus
    Vout = Vcc * np.tanh(diff * 50.0)
    Vout = _saturate(Vout + np.random.normal(0, NOISE, N), Vcc)
    return pd.DataFrame({'V_plus': V_plus, 'V_minus': V_minus,
                         'Vcc': Vcc, 'V_out': Vout})


GENERATORS = {
    'inverting':     gen_inverting,
    'non_inverting': gen_non_inverting,
    'buffer':        gen_buffer,
    'summing':       gen_summing,
    'difference':    gen_difference,
    'comparator':    gen_comparator,
}


def main():
    os.makedirs(cfg.DATA_DIR, exist_ok=True)
    for variant, fn in GENERATORS.items():
        df = fn()
        path = cfg.data_path(variant)
        df.to_csv(path, index=False)
        print(f"  saved {len(df):>6} rows -> {path}")


if __name__ == '__main__':
    main()
