"""학습 없이 또는 가볍게 동작하는 기준선(Baseline).

lexicon: 사람이 뉴스 헤드라인을 훑을 때 쓰는 '상승/하락' 류 키워드 판단을 흉내낸 규칙.
         사전은 평가 데이터를 보기 전에 작성했다(사전 튜닝으로 인한 평가 누출 방지).
"""
from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from . import LABELS

POS_WORDS = [
    "상승", "급등", "강세", "호조", "호실적", "개선", "증가", "확대", "성장", "흑자", "최대", "최고",
    "수주", "기대", "상향", "돌파", "회복", "수혜", "반등", "견조", "양호", "턴어라운드", "신고가",
]
NEG_WORDS = [
    "하락", "급락", "약세", "부진", "악화", "감소", "축소", "둔화", "적자", "손실", "우려", "하향",
    "리스크", "위기", "부담", "횡령", "배임", "소송", "중단", "취소", "저조", "충격", "신저가",
]


def lexicon_predict(text: str) -> str:
    pos = sum(text.count(w) for w in POS_WORDS)
    neg = sum(text.count(w) for w in NEG_WORDS)
    if pos > neg:
        return "POSITIVE"
    if neg > pos:
        return "NEGATIVE"
    return "NEUTRAL"


TARGET_TOKEN = " ＠대상＠ "


def mark_target(text: str, target: str) -> str:
    """대상 기업 언급을 특수 토큰으로 치환해 bag-of-ngram 모델이 '대상 주변 문맥'을 학습하게 한다."""
    if target and target in text:
        return text.replace(target, TARGET_TOKEN)
    return TARGET_TOKEN + text


class TfidfLR:
    def __init__(self, target_aware: bool):
        self.target_aware = target_aware
        self.pipe = make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True),
            LogisticRegression(max_iter=2000, C=4.0),
        )

    def _x(self, texts, targets):
        if self.target_aware:
            return [mark_target(t, a) for t, a in zip(texts, targets)]
        return list(texts)

    def fit(self, texts, targets, labels):
        self.pipe.fit(self._x(texts, targets), labels)
        return self

    def predict_proba(self, texts, targets) -> np.ndarray:
        p = self.pipe.predict_proba(self._x(texts, targets))
        order = [list(self.pipe.classes_).index(l) for l in LABELS]
        return p[:, order]


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()
