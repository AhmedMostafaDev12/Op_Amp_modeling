class Config:
    # ── Common paths ──────────────────────────────────────────────
    DATA_DIR    = 'data'
    OUTPUT_DIR  = 'outputs'
    PLOT_PATH   = 'outputs/{variant}_results.png'

    # ── Data generation ───────────────────────────────────────────
    N_SAMPLES    = 50_000
    NOISE_STD    = 0.04
    OFFSET_RANGE = (-0.05, 0.05)

    # Shared electrical ranges
    R_RANGE      = (1e3, 100e3)     # generic resistor sweep
    RIN_RANGE    = (1e3,  20e3)
    AMP_RANGE    = (0.5,   5.0)
    VCC_RANGE    = (5.0,  15.0)
    FREQS        = [50, 100, 200, 500]

    # ── Training ──────────────────────────────────────────────────
    TEST_SIZE   = 0.2
    BATCH_SIZE  = 256
    EPOCHS      = 20
    LR          = 1e-3
    SEED        = 42
    MIN_DELTA   = 1e-5
    PATIENCE    = 10
    SAVE_FREQ   = 5

    # ── Variant registry ──────────────────────────────────────────
    # Each variant: input column names + the target column name.
    # The dataset CSV for each variant lives at data/{variant}_dataset.csv.
    VARIANTS = {
        'inverting': {
            'inputs': ['V_in', 'Rf', 'Rin', 'Vcc'],
            'target': 'V_out',
        },
        'non_inverting': {
            'inputs': ['V_in', 'Rf', 'Rin', 'Vcc'],
            'target': 'V_out',
        },
        'buffer': {
            'inputs': ['V_in', 'Vcc'],
            'target': 'V_out',
        },
        'summing': {
            'inputs': ['V1', 'V2', 'R1', 'R2', 'Rf', 'Vcc'],
            'target': 'V_out',
        },
        'difference': {
            'inputs': ['V1', 'V2', 'R1', 'R2', 'Rf', 'Vcc'],
            'target': 'V_out',
        },
        'comparator': {
            'inputs': ['V_plus', 'V_minus', 'Vcc'],
            'target': 'V_out',
        },
    }

    # ── Per-variant artifact paths ────────────────────────────────
    @staticmethod
    def data_path(variant):    return f'data/{variant}_dataset.csv'
    @staticmethod
    def model_path(variant):   return f'outputs/{variant}_model.pth'
    @staticmethod
    def onnx_path(variant):    return f'outputs/{variant}_model.onnx'
    @staticmethod
    def scaler_x_path(variant): return f'outputs/{variant}_scaler_X.pkl'
    @staticmethod
    def scaler_y_path(variant): return f'outputs/{variant}_scaler_Y.pkl'
    @staticmethod
    def plot_path(variant):    return f'outputs/{variant}_results.png'
