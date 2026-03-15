class Config:
    # ___________ Paths _____________________________________
    DATA_PATH = 'data/opamp_dataset.csv'
    MODEL_PATH ='outputs/opamp_model.pth'
    ONNX_PATH = 'outputs/opamp_model.onnx'
    SCALER_X =  'outputs/scaler_X.pkl'
    SCALER_Y = 'outputs/scaler_y.pkl'
    PLOT_PATH = 'outputs/opamp_results.png'

    # __ Data generation ______________________________
    N_SAMPLES    = 50_000
    RF_RANGE     = (1e3,  100e3)
    RIN_RANGE    = (1e3,   20e3)
    AMP_RANGE    = (0.5,    5.0)
    VCC_RANGE    = (5.0,   15.0)
    FREQS        = [50, 100, 200, 500]
    NOISE_STD    = 0.04
    OFFSET_RANGE = (-0.05, 0.05)

    # ── Training ──────────────────────────────────────────────────
    TEST_SIZE    = 0.2
    BATCH_SIZE   = 256
    EPOCHS       = 20 
    LR           = 1e-3
    SEED         = 42
    MIN_DELTA   = 1e-5
    PATIENCE     = 10
    SAVE_FREQ    = 5