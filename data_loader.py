import gspread
import pandas as pd
from google.oauth2.service_account import Credentials

def load_data(st):
    SHEET_ID = st.secrets["SHEET_ID"]
    creds_info = st.secrets["GOOGLE_CREDENTIALS"]
    scopes = [
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/drive",
    ]
    creds = Credentials.from_service_account_info(creds_info, scopes=scopes)
    client = gspread.authorize(creds)
    ws = client.open_by_key(SHEET_ID).sheet1
    df = pd.DataFrame(ws.get_all_records())
    return df
