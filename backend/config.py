"""Cấu hình chung cho VN-Stock AI Pro."""
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(BASE_DIR, "data"))
CACHE_DIR = os.path.join(DATA_DIR, "cache")
MODEL_PATH = os.path.join(DATA_DIR, "model.joblib")
BACKTEST_PATH = os.path.join(DATA_DIR, "backtest.json")
DB_PATH = os.path.join(DATA_DIR, "predictions.db")
STATIC_DIR = os.path.join(BASE_DIR, "static")

for _d in (DATA_DIR, CACHE_DIR):
    os.makedirs(_d, exist_ok=True)

# Lịch sử dùng để huấn luyện (càng dài càng nhiều giai đoạn thị trường khác nhau)
START_DATE = os.environ.get("START_DATE", "2015-01-01")

# Rổ cổ phiếu dùng để huấn luyện chung (pooled) – VN30
UNIVERSE = os.environ.get(
    "UNIVERSE",
    "ACB,BCM,BID,BVH,CTG,FPT,GAS,GVR,HDB,HPG,LPB,MBB,MSN,MWG,PLX,"
    "SAB,SHB,SSB,SSI,STB,TCB,TPB,VCB,VHM,VIB,VIC,VJC,VNM,VPB,VRE",
).split(",")
INDEX_SYMBOL = "VNINDEX"

# Các khung dự báo (số phiên giao dịch)
HORIZONS = [5, 10, 20]

# Kiểm thử walk-forward
WF_MIN_TRAIN_DAYS = int(os.environ.get("WF_MIN_TRAIN_DAYS", 500))
WF_STEP_DAYS = int(os.environ.get("WF_STEP_DAYS", 126))  # huấn luyện lại mỗi ~6 tháng
TOP_K = 5                 # số mã chọn mỗi kỳ trong chiến lược thử nghiệm
COST_ROUNDTRIP = 0.003    # phí + thuế mua-bán ước tính 0,3%

# Mô hình được huấn luyện lại nếu cũ hơn số giờ này
RETRAIN_HOURS = float(os.environ.get("RETRAIN_HOURS", 20))

# Bộ nhớ đệm dữ liệu
PRICE_CACHE_HOURS = 4
SLOW_CACHE_HOURS = 24
