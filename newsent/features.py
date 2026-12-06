"""고정(frozen) KR-FinBert 인코더에서 문장/대상 특징을 추출한다.

CPU 환경에서 전체 미세조정은 16문장 fwd+bwd에 약 17초가 걸려(2 epoch x 2 설정 약 9시간)
현실적이지 않아, 인코더는 고정하고 특징을 한 번만 추출한 뒤 가벼운 분류기를 학습한다.

특징
- cls:    마지막 층 [CLS] 벡터            -> 문장 단위(대상 비인지)
- target: 대상 기업 언급 토큰들의 평균 벡터 -> 대상 인지 (언급이 없으면 cls로 대체)
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import torch

from .bert import BASE_MODEL

torch.set_num_threads(os.cpu_count() or 4)
MAX_LEN = 160  # 데이터 최대 216자, 토큰화 후 160 이내 (잘림 방지)


def target_token_mask(offsets, text: str, target: str) -> np.ndarray:
    """offset_mapping에서 대상 문자열의 모든 등장 위치와 겹치는 토큰을 True로 표시."""
    spans, start = [], 0
    while target:
        i = text.find(target, start)
        if i < 0:
            break
        spans.append((i, i + len(target)))
        start = i + len(target)
    mask = np.zeros(len(offsets), dtype=bool)
    for k, (s, e) in enumerate(offsets):
        if e > s and any(s < se and e > ss for ss, se in spans):
            mask[k] = True
    return mask


class Encoder:
    def __init__(self, path: str = BASE_MODEL):
        from transformers import AutoModel, AutoTokenizer
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()  # 분류 헤드 미사용 경고(의도된 동작) 숨김
        hf_logging.disable_progress_bar()

        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModel.from_pretrained(path).eval()

    @torch.no_grad()
    def encode(self, texts: list[str], targets: list[str], batch_size: int = 32, log=None) -> dict:
        n = len(texts)
        order = np.argsort([len(t) for t in texts])  # 길이순 배치로 패딩 낭비 감소
        cls = np.zeros((n, self.model.config.hidden_size), dtype=np.float32)
        tgt = np.zeros_like(cls)
        found = np.zeros(n, dtype=bool)
        t0 = time.time()
        for b in range(0, n, batch_size):
            idx = order[b:b + batch_size]
            bt = [texts[i] for i in idx]
            enc = self.tok(bt, truncation=True, max_length=MAX_LEN, padding=True,
                           return_offsets_mapping=True, return_tensors="pt")
            offsets = enc.pop("offset_mapping").tolist()
            h = self.model(**enc).last_hidden_state.numpy()
            for j, i in enumerate(idx):
                cls[i] = h[j, 0]
                m = target_token_mask(offsets[j], texts[i], targets[i])
                if m.any():
                    tgt[i] = h[j, m].mean(0)
                    found[i] = True
                else:
                    tgt[i] = h[j, 0]
            if log and (b // batch_size) % 20 == 0:
                log(f"{b}/{n} {time.time() - t0:.0f}s")
        return {"cls": cls, "target": tgt, "found": found}


def cached_features(name: str, texts, targets, cache_dir: Path, log=print) -> dict:
    path = cache_dir / f"{name}.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    feats = Encoder().encode(list(texts), list(targets), log=log)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **feats)
    return feats
