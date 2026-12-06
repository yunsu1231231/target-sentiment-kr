"""test 예측 파일로 최종 보고 지표 계산 (재학습 없음).

- 판정 보류(임계값은 dev에서 결정된 config 값) 적용 시 커버리지/정확도
- 기준선 대비 개선폭의 paired bootstrap 95% 신뢰구간
- 헤드라인형(마침표로 끝나지 않는 짧은 문장) / 리포트형 문장별 성능
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from newsent import LABELS  # noqa: E402

P = ROOT / "results" / "preds"
FINAL, BASES = "frozen_cls_target", ["finbert_zeroshot", "tfidf_target", "frozen_cls", "lexicon"]
cfg = json.loads((ROOT / "config" / "service.json").read_text(encoding="utf-8"))
load = lambda m: pd.read_csv(P / f"{m}_test.csv")  # noqa: E731
fin = load(FINAL)
gold = fin["SENTIMENT"].to_numpy()
rng = np.random.default_rng(0)
B = 2000
idx = rng.integers(0, len(fin), size=(B, len(fin)))


def mf1(g, p):
    return f1_score(g, p, labels=LABELS, average="macro", zero_division=0)


report = {"final_method": FINAL, "threshold": cfg["threshold"], "n_test": len(fin)}

# 1) 판정 보류
conf = fin[[f"p_{l}" for l in LABELS]].max(axis=1).to_numpy()
ok = (fin["pred"] == fin["SENTIMENT"]).to_numpy()
m = conf >= cfg["threshold"]
report["abstain"] = {"coverage": round(m.mean(), 4), "accuracy_answered": round(ok[m].mean(), 4),
                     "accuracy_abstained": round(ok[~m].mean(), 4), "accuracy_all": round(ok.mean(), 4)}

# 2) paired bootstrap: 같은 재표본에서 두 방법의 차이
report["bootstrap_vs"] = {}
for b in BASES:
    base = load(b)
    assert (base["SID"] == fin["SID"]).all()
    bp, fp = base["pred"].to_numpy(), fin["pred"].to_numpy()
    conf_mask = fin["conflict"].to_numpy()
    d_f1, d_cacc = [], []
    for ix in idx:
        d_f1.append(mf1(gold[ix], fp[ix]) - mf1(gold[ix], bp[ix]))
        c = ix[conf_mask[ix]]
        d_cacc.append((fp[c] == gold[c]).mean() - (bp[c] == gold[c]).mean())
    report["bootstrap_vs"][b] = {
        "macro_f1_diff": round(mf1(gold, fp) - mf1(gold, bp), 4),
        "macro_f1_diff_ci95": [round(float(np.percentile(d_f1, q)), 4) for q in (2.5, 97.5)],
        "conflict_acc_diff_ci95": [round(float(np.percentile(d_cacc, q)), 4) for q in (2.5, 97.5)],
    }

# 3) 문장 유형별
style = np.where(fin["SRC"].str.strip().str.endswith("."), "report_like", "headline_like")
report["by_style"] = {}
for s in ["headline_like", "report_like"]:
    k = style == s
    row = {"n": int(k.sum())}
    for meth in [FINAL, "finbert_zeroshot", "tfidf_target"]:
        p = load(meth)["pred"].to_numpy()
        row[meth] = {"accuracy": round(float((p[k] == gold[k]).mean()), 4),
                     "macro_f1": round(float(mf1(gold[k], p[k])), 4)}
    row["final_coverage_at_threshold"] = round(float(m[k].mean()), 4)
    row["final_accuracy_answered"] = round(float(ok[k & m].mean()), 4)
    report["by_style"][s] = row

out = ROOT / "results" / "final_test_report.json"
out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=1))
