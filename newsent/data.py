"""KorFin-ASC 로드 및 문장 단위 그룹 분할.

같은 문장(SID 접두사)에 여러 대상 기업 라벨이 붙어 있으므로 행 단위 랜덤 분할을 하면
같은 문장이 train/test에 동시에 들어가 평가가 부풀려진다. 문장 단위로 분할한다.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "korfin_asc.parquet"
SPLIT_FILE = ROOT / "data" / "splits.json"
RAW_URL = (
    "https://huggingface.co/datasets/amphora/korfin-asc/resolve/main/"
    "data/train-00000-of-00001-44ba6365e50c2c0a.parquet"
)
SEED = 42
RATIOS = (0.7, 0.15, 0.15)


def download_raw() -> Path:
    if RAW.exists():
        return RAW
    import urllib.request

    RAW.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(RAW_URL, RAW)
    return RAW


def load_raw() -> pd.DataFrame:
    df = pd.read_parquet(download_raw())
    df["sent_id"] = df["SID"].str.split("_").str[0]
    # 같은 문장 내에서 대상별 라벨이 서로 다른지 여부 (오류 분석용)
    n_labels = df.groupby("sent_id")["SENTIMENT"].transform("nunique")
    df["conflict"] = n_labels > 1
    return df


def make_splits(df: pd.DataFrame, seed: int = SEED) -> dict[str, list[str]]:
    sent_ids = sorted(df["sent_id"].unique())
    random.Random(seed).shuffle(sent_ids)
    n = len(sent_ids)
    a = int(n * RATIOS[0])
    b = a + int(n * RATIOS[1])
    return {"train": sent_ids[:a], "dev": sent_ids[a:b], "test": sent_ids[b:]}


def get_splits() -> dict[str, pd.DataFrame]:
    df = load_raw()
    if SPLIT_FILE.exists():
        ids = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    else:
        ids = make_splits(df)
        SPLIT_FILE.write_text(json.dumps(ids, ensure_ascii=False), encoding="utf-8")
    return {k: df[df["sent_id"].isin(set(v))].reset_index(drop=True) for k, v in ids.items()}


if __name__ == "__main__":
    for name, part in get_splits().items():
        print(name, len(part), part["sent_id"].nunique(),
              part["SENTIMENT"].value_counts(normalize=True).round(3).to_dict(),
              "conflict_rows=%.3f" % part["conflict"].mean())
