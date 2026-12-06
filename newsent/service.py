"""대상 기업별 헤드라인 감정 판정 + 가드레일 + 집계.

가드레일
1) 대상 미언급: 제목에 대상 기업명/별칭이 없으면 판정하지 않는다(검색 결과에 관련 없는 기사 포함).
2) 판정 보류: 최고 확률이 임계값 미만이면 UNCERTAIN으로 표시한다(임계값은 dev에서 결정).
3) 해석 제한: 감정 집계는 기사 논조 요약일 뿐, 주가 예측이나 투자 권유가 아님을 출력에 명시한다.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import ABSTAIN, LABELS
from .data import ROOT
from .matching import find_mention

MODEL_DIR = ROOT / "models"
HEAD_PATH = MODEL_DIR / "head.joblib"
CONFIG_PATH = ROOT / "config" / "service.json"
DISCLAIMER = ("기사 제목의 논조를 대상 기업 관점에서 분류한 결과이며, "
              "주가 예측이나 투자 권유가 아닙니다. 판정 근거가 된 제목을 직접 확인하세요.")


@dataclass
class Judgement:
    title: str
    target: str
    label: str            # NEGATIVE/NEUTRAL/POSITIVE/UNCERTAIN/NOT_MENTIONED
    confidence: float
    probs: dict
    source: str = ""
    link: str = ""


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def decide(probs: np.ndarray, threshold: float) -> tuple[str, float]:
    i = int(np.argmax(probs))
    conf = float(probs[i])
    return (LABELS[i] if conf >= threshold else ABSTAIN), conf


def summarize(items: list[Judgement]) -> dict:
    judged = [j for j in items if j.label != "NOT_MENTIONED"]
    c = Counter(j.label for j in judged)
    decided = sum(c[l] for l in LABELS)
    return {
        "total_headlines": len(items),
        "mentioned": len(judged),
        "counts": {l: c.get(l, 0) for l in LABELS + [ABSTAIN]},
        "not_mentioned": len(items) - len(judged),
        "net_tone": round((c["POSITIVE"] - c["NEGATIVE"]) / decided, 3) if decided else None,
    }


class Analyzer:
    def __init__(self):
        import joblib

        from .features import Encoder

        if not HEAD_PATH.exists():
            raise SystemExit("models/head.joblib 없음: python -m newsent.build 를 먼저 실행하세요.")
        self.cfg = load_config()
        self.head = joblib.load(HEAD_PATH)
        self.encoder = Encoder()

    def analyze(self, target: str, headlines) -> dict:
        surfaces = [find_mention(h.title, target) for h in headlines]
        mentioned = [(h, s) for h, s in zip(headlines, surfaces) if s]
        results: list[Judgement] = []
        if mentioned:
            # 대상 span pooling은 제목에 실제 등장한 표기(별칭 포함) 위치를 사용한다
            feats = self.encoder.encode([h.title for h, _ in mentioned], [s for _, s in mentioned])
            proba = self.head.predict_proba(feats)
            for (h, _), p in zip(mentioned, proba):
                label, conf = decide(p, self.cfg["threshold"])
                results.append(Judgement(h.title, target, label, round(conf, 3),
                                         dict(zip(LABELS, np.round(p, 3).tolist())), h.source, h.link))
        for h, s in zip(headlines, surfaces):
            if not s:
                results.append(Judgement(h.title, target, "NOT_MENTIONED", 0.0, {}, h.source, h.link))
        return {"target": target, "summary": summarize(results), "model": self.cfg,
                "disclaimer": DISCLAIMER, "items": [asdict(r) for r in results]}
