import glob
import pandas as pd
from src.config import RAW_DATA_DIR

def load_raw_data():
    files = glob.glob(f"{RAW_DATA_DIR}/*.xlsx")
    if not files:
        raise ValueError("data/raw 폴더에 엑셀 파일이 없습니다.")

    dfs = [pd.read_excel(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)

    df = df[['원문', '번역문']].rename(columns={
        '원문': 'source',
        '번역문': 'translation'
    })
    return df