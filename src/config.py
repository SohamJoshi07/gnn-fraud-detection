from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parent.parent
DATA_DIR    = ROOT / "data"
MODEL_DIR   = ROOT / "models"
OUTPUT_DIR  = ROOT / "outputs"

TRAIN_TXN   = DATA_DIR / "train_transaction.csv"
TRAIN_ID    = DATA_DIR / "train_identity.csv"
TEST_TXN    = DATA_DIR / "test_transaction.csv"
TEST_ID     = DATA_DIR / "test_identity.csv"

# ── Data ──────────────────────────────────────────────────────────────────────
RANDOM_SEED     = 42
TRAIN_VAL_SPLIT = 0.15          # 15 % of train used for validation
TARGET_COL      = "isFraud"

# Known IEEE-CIS transaction columns
TXN_NUMERIC_COLS = (
    ["TransactionID", "isFraud", "TransactionDT", "TransactionAmt"]
    + [f"C{i}" for i in range(1, 15)]       # C1-C14  (counting features)
    + [f"D{i}" for i in range(1, 16)]       # D1-D15  (timedelta features)
    + [f"M{i}" for i in range(1, 10)]       # M1-M9   (match features)
    + [f"V{i}" for i in range(1, 340)]      # V1-V339 (Vesta engineered)
)

TXN_CATEGORICAL_COLS = [
    "ProductCD", "card1", "card2", "card3", "card4", "card5", "card6",
    "addr1", "addr2", "P_emaildomain", "R_emaildomain",
]

# Identity columns (note: train uses id_XX, test uses id-XX — normalised in loader)
ID_NUMERIC_COLS      = [f"id_{i:02d}" for i in range(1,  39)]
ID_CATEGORICAL_COLS  = ["DeviceType", "DeviceInfo",
                         "id_12", "id_15", "id_16", "id_23",
                         "id_27", "id_28", "id_29", "id_30",
                         "id_31", "id_33", "id_34", "id_35",
                         "id_36", "id_37", "id_38"]

# Graph edge types — transactions sharing these values get connected
EDGE_KEYS = ["card1", "card2", "addr1", "P_emaildomain", "R_emaildomain"]

# ── Model ─────────────────────────────────────────────────────────────────────
HIDDEN_DIM   = 128
NUM_LAYERS   = 3
DROPOUT      = 0.3
HEADS        = 4           # GAT attention heads

# ── Training ─────────────────────────────────────────────────────────────────
EPOCHS       = 100
LR           = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE     = 15          # early stopping patience
BATCH_SIZE   = 4096        # GraphSAGE mini-batch node count
POS_WEIGHT   = 30.0        # BCE pos_weight for class imbalance (~0.035 fraud rate)

# ── Evaluation ────────────────────────────────────────────────────────────────
RECALL_AT_K  = 500         # recall@500 — top flagged transactions
