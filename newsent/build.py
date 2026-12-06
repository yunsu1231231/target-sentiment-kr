"""서비스용 분류기 학습 및 판정 보류 임계값 결정.

python -m newsent.build [--kind cls_target] [--min-precision 0.85]

- 분류기: train 분할로만 학습.
- 임계값: dev 분할에서 '답한 샘플의 정확도 >= min_precision'을 만족하는 가장 낮은 임계값
  (= 커버리지 최대). test 분할은 사용하지 않는다.
"""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np

from . import LABELS
from .data import get_splits
from .eval import _feats
from .head import Head
from .service import CONFIG_PATH, HEAD_PATH


def coverage_curve(proba: np.ndarray, gold: list[str], grid=None) -> list[dict]:
    grid = grid if grid is not None else np.round(np.arange(0.34, 0.99, 0.02), 2)
    conf = proba.max(1)
    correct = np.array([LABELS[i] == g for i, g in zip(proba.argmax(1), gold)])
    out = []
    for t in grid:
        m = conf >= t
        out.append({"threshold": float(t), "coverage": round(float(m.mean()), 4),
                    "accuracy": round(float(correct[m].mean()), 4) if m.any() else None})
    return out


def pick_threshold(curve: list[dict], min_precision: float) -> dict:
    ok = [c for c in curve if c["accuracy"] is not None and c["accuracy"] >= min_precision]
    return min(ok, key=lambda c: c["threshold"]) if ok else curve[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="cls_target")
    ap.add_argument("--min-precision", type=float, default=0.85)
    a = ap.parse_args()
    s = get_splits()
    train, dev = s["train"], s["dev"]
    head = Head(a.kind).fit(_feats("train", train), train["SENTIMENT"], train["sent_id"])
    curve = coverage_curve(head.predict_proba(_feats("dev", dev)), list(dev["SENTIMENT"]))
    chosen = pick_threshold(curve, a.min_precision)
    HEAD_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(head, HEAD_PATH)
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    cfg = {"encoder": "snunlp/KR-FinBert-SC (frozen)", "head": f"LogisticRegressionCV on {a.kind}",
           "C": float(head.pipe[-1].C_[0]), "threshold": chosen["threshold"],
           "threshold_rule": f"dev accuracy on answered >= {a.min_precision}, max coverage",
           "dev_at_threshold": chosen, "version": "1"}
    CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    (CONFIG_PATH.parent.parent / "results" / "coverage_dev.json").write_text(
        json.dumps(curve, indent=1), encoding="utf-8")
    print(json.dumps(cfg, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
