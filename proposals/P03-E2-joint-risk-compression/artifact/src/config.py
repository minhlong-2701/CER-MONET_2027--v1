"""Central configuration for the E2 joint-risk compression artifact.

Everything that affects a number in the paper lives here. Values marked FROZEN were fixed on
validation data before the test split was first evaluated (see artifact/gates.json and RUNLOG.md).
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # artifact/
RESULTS = os.path.join(ROOT, "results")
CACHE = os.path.join(ROOT, "cache")
DATA_ROOT = os.path.abspath(os.environ.get("JERA_DATA_ROOT",
                                           os.path.join(ROOT, "..", "..", "..", "shared", "data")))
# SHA-256 of the raw downloads; check_data.py refuses to continue if they differ
EXPECTED_SHA256 = {"electricity": "f6c4d0e0df12ecdb9ea008dd6eef3518adb52c559d04a9bac2e1b81dcfc8d4e1",
                   "etth1": "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066"}
GEN_DIR = os.path.abspath(os.path.join(ROOT, "..", "manuscript", "generated"))

# ---------------------------------------------------------------- data / windows
LOOKBACK = 48            # hours of history fed to the model
HORIZON = 6              # forecast steps; joint dimension d = N * HORIZON
SEASON = 24              # seasonal lag for the MASE scale

DATASETS = ["synth_gauss", "synth_t4", "electricity", "etth1"]
SEEDS = [0, 1, 2, 3, 4]  # model-training seeds (data and CRN draws are fixed per dataset)

SYNTH = dict(N=12, T=15000, k_factors=2, ar=0.7, c_ar=0.98, c_sd=0.2, diag_sd=0.5,
             season_amp=1.0, data_seed=1234)
ELEC_N_CLIENTS = 16
ELEC_SUBSET_SEED = 7

# ---------------------------------------------------------------- model
HIDDEN = 256
N_BLOCKS = 2
RANK = 8
EPOCHS = 40
BATCH = 256
LR = 1e-3
WEIGHT_DECAY = 1e-5
TORCH_THREADS = 2
# Base model per dataset. The values above (lookback 48, hidden 256, no anchor, 40 epochs) were the
# frozen pre-test base model; BASE below is the POST-FREEZE base-model fix (residual over a learned
# persistence/seasonal-naive anchor), chosen on validation data only by src/tune_base.py
# (results/tune_base.csv; rule: lowest mean selection-half joint NLL over seeds 0-1). See RUNLOG.md.
BASE_DEFAULT = dict(lookback=LOOKBACK, hidden=HIDDEN, anchor="none", epochs=EPOCHS)
_B = dict(lookback=48, hidden=128, epochs=40)
BASE = {"synth_gauss": dict(_B, anchor="mix_rel"), "synth_t4": dict(_B, anchor="mix"),
        "electricity": dict(_B, anchor="mix_rel"), "etth1": dict(_B, anchor="mix_rel")}
MAX_LOOKBACK = 168               # first usable origin for every candidate lookback (same origins for all)

# ---------------------------------------------------------------- quantisation
TIERS = [2, 3, 4, 6, 8]          # weight bit-widths available to every allocator
BUDGET_BITS = [2.5, 3, 4]        # matched-byte budgets = bytes of the uniform INT-b model (2.5: midpoint of U2,U3)
PRIMARY_BUDGET = 3               # primary endpoint budget (FROZEN, gates.json)
TQS_PROBE_BITS = 6               # TQS quantisation probe (Pavlova et al. use 6-bit for TimesFM)
HUTCHINSON_ITERS = 32
SENS_WINDOWS = 512               # windows used by gradient-based sensitivity estimates

# ---------------------------------------------------------------- evaluation
N_SAMPLES = 400                  # joint predictive samples per window (final evaluation)
N_SAMPLES_PROBE = 256            # samples per window for allocator probes (validation only)
N_SAMPLES_VS = 100               # samples used in the variogram score
TRUTH_SAMPLES = 2000             # Monte-Carlo draws from the true synthetic process
ALPHA = 0.2                      # 80% central intervals for marginal coverage
RECAL_GRID = 201                 # probability levels of the per-coordinate quantile recalibration map
COPULA_SHRINK = 0.1              # shrinkage of the static copula correlation toward identity
CRN_SEED = 99                    # common random numbers shared by all model variants
BOOT_REPS = 2000
BOOT_SEED = 5
BLOCK_LEN = 48                   # moving-block length (origins) for the block bootstrap
