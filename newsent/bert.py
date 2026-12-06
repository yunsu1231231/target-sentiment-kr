"""KR-FinBert-SC 문장 단위 감정 분류기 (추가 학습 없음, 기준선용).

문장만 보고 판정하므로 한 문장에 여러 기업이 있을 때 기업별 감정을 구분하지 못한다.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from . import LABELS

BASE_MODEL = "snunlp/KR-FinBert-SC"
MAX_LEN = 160
torch.set_num_threads(os.cpu_count() or 4)


class FinBert:
    def __init__(self, path: str = BASE_MODEL):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()
        # 모델 라벨 순서가 프로젝트 라벨 순서와 같은지 확인 (불일치 시 조용한 오분류 방지)
        id2label = {int(k): v.upper() for k, v in self.model.config.id2label.items()}
        assert [id2label[i] for i in range(len(LABELS))] == LABELS, id2label

    @torch.no_grad()
    def predict_proba(self, texts, batch_size: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok(list(texts[i:i + batch_size]), truncation=True, max_length=MAX_LEN,
                           padding=True, return_tensors="pt")
            out.append(torch.softmax(self.model(**enc).logits, -1).numpy())
        return np.concatenate(out) if out else np.zeros((0, len(LABELS)))
