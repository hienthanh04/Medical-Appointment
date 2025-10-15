import streamlit as st
import pandas as pd
import gspread
import json
from google.oauth2.service_account import Credentials
from ai_analysis import train_and_evaluate

st.set_page_config(page_title="Clinic Appointments", layout="wide")
st.title("📊 Clinic Appointments Dashboard")
st.caption("Đang khởi tạo...")

SHEET_ID = st.secrets.get("SHEET_ID")
SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
]

def _parse_credentials():
    st.write("🔎 Check secrets...")
    if SHEET_ID is None or len(str(SHEET_ID).strip()) < 20:
        st.error("SHEET_ID không hợp lệ. Hãy đưa **ID** của Google Sheet (không phải cả URL).")
        st.stop()

    raw = st.secrets.get("GOOGLE_CREDENTIALS")
    if raw is None:
        st.error("Không thấy GOOGLE_CREDENTIALS trong secrets.")
        st.stop()

    # raw có thể là JSON string hoặc đã là dict (bảng TOML)
    if isinstance(raw, str):
        try:
            info = json.loads(raw)
        except json.JSONDecodeError:
            st.error("GOOGLE_CREDENTIALS là chuỗi nhưng không parse được JSON. Kiểm tra dấu ngoặc kép/escape.")
            st.stop()
    else:
        # streamlit TOML trả về một Mapping (dict-like)
        info = dict(raw)

    # Sửa lỗi key bị mất newline
    pk = info.get("private_key", "")
    if "\\n" in pk:
        info["private_key"] = pk.replace("\\n", "\n")

    # Kiểm tra vài trường bắt buộc
    for k in ["type", "project_id", "private_key", "client_email", "token_uri"]:
        if not info.get(k):
            st.error(f"GOOGLE_CREDENTIALS thiếu trường: `{k}`")
            st.stop()

    st.info(f"Using service account: **{info.get('client_email')}**")
    return info

@st.cache_resource(ttl=3600, show_spinner=False)
def get_ws():
    info = _parse_credentials()
    st.write("🔐 Đang tạo credentials...")
    creds = Credentials.from_service_account_info(info, scopes=SCOPES)
    st.write("🔗 Đang authorize gspread...")
    client = gspread.authorize(creds)
    st.write("📄 Đang mở Google Sheet...")
    sh = client.open_by_key(SHEET_ID)
    return sh.sheet1

def load_df():
    try:
        with st.spinner("🔌 Đang kết nối Google Sheets..."):
            ws = get_ws()
            st.write("⬇️ Đang tải dữ liệu...")
            # get_all_values ổn định hơn ở một số bản gspread
            values = ws.get_all_values()
            if not values:
                return pd.DataFrame(), None
            df = pd.DataFrame(values[1:], columns=values[0])

        # Chuẩn hóa cột ngày & No-show
        for col in ["ScheduledDay", "AppointmentDay"]:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")
        if "No-show" in df.columns:
            df["No-show"] = df["No-show"].astype(str).str.strip().str.title()
        return df, None
    except Exception as e:
        return None, e

df, err = load_df()

if err is not None:
    st.error("❌ Không kết nối được Google Sheets.")
    st.exception(err)
    st.info(
        "Checklist nhanh:\n"
        "• `SHEET_ID` là **ID** (không phải URL)\n"
        "• Đã **share** sheet cho `client_email` trong secrets (Editor)\n"
        "• Đã bật **Google Sheets API** + **Drive API** cho project của service account\n"
        "• Mạng/VPN không chặn Google APIs\n"
    )
    st.stop()

st.success(f"✅ Đã tải {len(df):,} dòng.")

# ======= HIỂN THỊ DỮ LIỆU THEO TRANG =======
page_size = 50  # số dòng mỗi trang
page = st.number_input(
    "Trang:",
    min_value=1,
    max_value=(len(df) // page_size) + 1,
    value=1,
    step=1
)

start = (page - 1) * page_size
end = start + page_size

st.dataframe(df.iloc[start:end])
st.caption(f"Đang hiển thị {start + 1:,} – {min(end, len(df)):,} / {len(df):,} dòng")


st.header("🧠 Phân tích bằng AI")

# Bật/tắt train toàn bộ dữ liệu
use_full = st.toggle("Huấn luyện trên **toàn bộ** dữ liệu", value=False)

# Slider chỉ dùng khi KHÔNG train full
if not use_full:
    sample = st.slider("Lấy mẫu dữ liệu huấn luyện", 5000, min(len(df), 80000), 20000, step=5000)
    df_train = df.sample(n=sample, random_state=42) if len(df) > sample else df.copy()
else:
    df_train = df  # train full

if st.button("🚀 Chạy phân tích AI"):
    with st.spinner(f"Đang huấn luyện mô hình trên {'toàn bộ' if use_full else f'{len(df_train):,}'} dòng..."):
        model, report, cm, features = train_and_evaluate(df_train)
    st.success("Huấn luyện hoàn tất ✅")

    st.subheader("📋 Báo cáo phân loại")
    st.json(report)

    st.subheader("🔢 Ma trận nhầm lẫn")
    st.write(pd.DataFrame(cm, index=["True","False"],
                          columns=["Positives","Negatives"]))

    st.subheader("⭐ Độ quan trọng đặc trưng (Feature importance)")
    import numpy as np
    fi = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
    st.bar_chart(fi)

