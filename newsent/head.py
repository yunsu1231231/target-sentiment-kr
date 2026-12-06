"""고정 인코더 특징 위에서 학습하는 경량 분류기.

정규화 강도 C는 train 내부 5-fold 교차검증으로만 고른다(dev/test 미사용).
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import LABELS

FEATURE_SETS = {
    "cls": ("cls",),               # 문장 단위
    "target": ("target",),         # 대상 언급 위치만
    "cls_target": ("cls", "target"),  # 문장 + 대상
}


def build(feats: dict, kind: str) -> np.ndarray:
    return np.concatenate([feats[k] for k in FEATURE_SETS[kind]], axis=1)


class Head:
    def __init__(self, kind: str):
        self.kind = kind
        self.pipe = None

    def fit(self, feats: dict, labels, groups):
        """groups(문장 ID)로 fold를 나눠 같은 문장이 fold 사이에 새지 않게 한다."""
        x, y = build(feats, self.kind), list(labels)
        folds = list(GroupKFold(n_splits=5).split(x, y, groups))
        self.pipe = make_pipeline(
            StandardScaler(),
            LogisticRegressionCV(Cs=[0.001, 0.003, 0.01, 0.03, 0.1], cv=folds, max_iter=3000,
                                 scoring="f1_macro", random_state=0),
        ).fit(x, y)
        return self

    def predict_proba(self, feats: dict) -> np.ndarray:
        p = self.pipe.predict_proba(build(feats, self.kind))
        order = [list(self.pipe.classes_).index(l) for l in LABELS]
        return p[:, order]
