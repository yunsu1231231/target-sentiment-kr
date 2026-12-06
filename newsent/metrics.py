from __future__ import annotations

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from . import ABSTAIN, LABELS


def evaluate(gold: list[str], pred: list[str], conflict: list[bool] | None = None) -> dict:
    """macro-F1/정확도. pred에 ABSTAIN이 있으면 커버리지와 답한 샘플 기준 지표를 따로 낸다."""
    answered = [i for i, p in enumerate(pred) if p != ABSTAIN]
    g = [gold[i] for i in answered]
    p = [pred[i] for i in answered]
    out = {
        "n": len(gold),
        "coverage": round(len(answered) / len(gold), 4) if gold else 0.0,
        "accuracy": round(accuracy_score(g, p), 4) if g else 0.0,
        "macro_f1": round(f1_score(g, p, labels=LABELS, average="macro", zero_division=0), 4) if g else 0.0,
        "per_class_f1": dict(zip(LABELS, [round(x, 4) for x in f1_score(
            g, p, labels=LABELS, average=None, zero_division=0)])) if g else {},
        "confusion": confusion_matrix(g, p, labels=LABELS).tolist() if g else [],
    }
    if conflict is not None:
        for flag, key in ((True, "conflict"), (False, "non_conflict")):
            idx = [i for i in answered if conflict[i] == flag]
            if idx:
                out[f"accuracy_{key}"] = round(accuracy_score(
                    [gold[i] for i in idx], [pred[i] for i in idx]), 4)
                out[f"n_{key}"] = len(idx)
    return out
