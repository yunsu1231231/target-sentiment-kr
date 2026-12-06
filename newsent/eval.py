"""방법별 예측 생성 및 평가.

python -m newsent.eval --split dev --method all
python -m newsent.eval --split test --method all --final   # 최종 1회만
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import LABELS
from .baselines import TfidfLR, lexicon_predict
from .data import ROOT, get_splits
from .metrics import evaluate

RESULTS = ROOT / "results"
PREDS = RESULTS / "preds"

FEATURES = ROOT / ".cache" / "features"

METHODS = ["majority", "lexicon", "tfidf_sentence", "tfidf_target", "finbert_zeroshot",
           "frozen_cls", "frozen_target", "frozen_cls_target"]


def _feats(name: str, df: pd.DataFrame) -> dict:
    from .features import cached_features
    return cached_features(name, df["SRC"], df["ASPECT"], FEATURES)


def predict(method: str, train: pd.DataFrame, part: pd.DataFrame, split: str) -> np.ndarray:
    """(n, 3) 확률 행렬을 반환. 규칙 기반 방법은 one-hot."""
    texts, targets = list(part["SRC"]), list(part["ASPECT"])
    if method == "majority":
        lab = train["SENTIMENT"].mode()[0]
        return np.tile(np.eye(3)[LABELS.index(lab)], (len(part), 1))
    if method == "lexicon":
        return np.eye(3)[[LABELS.index(lexicon_predict(t)) for t in texts]]
    if method.startswith("tfidf_"):
        m = TfidfLR(target_aware=method == "tfidf_target")
        m.fit(list(train["SRC"]), list(train["ASPECT"]), list(train["SENTIMENT"]))
        return m.predict_proba(texts, targets)
    if method == "finbert_zeroshot":
        from .bert import FinBert
        return FinBert().predict_proba(texts)
    if method.startswith("frozen_"):
        from .head import Head
        head = Head(method[len("frozen_"):]).fit(_feats("train", train), train["SENTIMENT"], train["sent_id"])
        return head.predict_proba(_feats(split, part))
    raise ValueError(method)


def run(split: str, methods: list[str]) -> dict:
    splits = get_splits()
    train, part = splits["train"], splits[split]
    PREDS.mkdir(parents=True, exist_ok=True)
    summary = {}
    for m in methods:
        t0 = time.time()
        proba = predict(m, train, part, split)
        sec = time.time() - t0
        pred = [LABELS[i] for i in proba.argmax(1)]
        res = evaluate(list(part["SENTIMENT"]), pred, list(part["conflict"]))
        res["seconds"] = round(sec, 1)
        summary[m] = res
        out = part[["SID", "TYPE", "SRC", "ASPECT", "SENTIMENT", "conflict"]].copy()
        out["pred"] = pred
        for i, l in enumerate(LABELS):
            out[f"p_{l}"] = proba[:, i].round(4)
        out.to_csv(PREDS / f"{m}_{split}.csv", index=False, encoding="utf-8-sig")
        print(f"{m:22s} acc={res['accuracy']:.4f} macroF1={res['macro_f1']:.4f} "
              f"conflict_acc={res.get('accuracy_conflict', 0):.4f} ({sec:.0f}s)", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--method", default="all")
    ap.add_argument("--final", action="store_true", help="test 분할 평가 허용")
    a = ap.parse_args()
    if a.split == "test" and not a.final:
        raise SystemExit("test 분할은 최종 평가에서만 사용한다: --final 필요")
    methods = METHODS if a.method == "all" else a.method.split(",")
    summary = run(a.split, methods)
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"metrics_{a.split}.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    old.update(summary)
    path.write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
