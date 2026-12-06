"""README 그림 생성 (results/*.json → assets/*.png). 재학습 없이 저장된 결과만 사용."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets"
OUT.mkdir(exist_ok=True)

ACCENT, MUTED = "#257de0", "#b4b4b4"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "Malgun Gothic", "font.size": 11, "axes.unicode_minus": False,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})

test = json.loads((ROOT / "results" / "metrics_test.json").read_text(encoding="utf-8"))
final = json.loads((ROOT / "results" / "final_test_report.json").read_text(encoding="utf-8"))
curve = json.loads((ROOT / "results" / "coverage_dev.json").read_text(encoding="utf-8"))
cfg = json.loads((ROOT / "config" / "service.json").read_text(encoding="utf-8"))

# 1) 방법별 비교: 같은 0~1 척도의 두 지표 -> 두 패널(이중 축 금지)
methods = [("lexicon", "키워드 사전"), ("finbert_zeroshot", "KR-FinBert-SC\n(문장 단위)"),
           ("frozen_cls", "고정 인코더\n[CLS]만"), ("frozen_cls_target", "newsent\n(+대상 위치)")]
panels = [("macro_f1", "전체 macro-F1"), ("accuracy_conflict", "기업별 감정이 엇갈리는 문장 정확도")]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, (key, title) in zip(axes, panels):
    vals = [test[m][key] for m, _ in methods]
    colors = [ACCENT if m == "frozen_cls_target" else MUTED for m, _ in methods]
    ax.barh(range(len(methods)), vals, color=colors, height=0.6, edgecolor="white", linewidth=2)
    for i, v in enumerate(vals):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center", color=TEXT,
                fontweight="bold" if methods[i][0] == "frozen_cls_target" else "normal")
    ax.set_title(title, loc="left", color=TEXT, fontsize=12)
    ax.set_xlim(0, 0.85)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
axes[0].set_yticks(range(len(methods)), [n for _, n in methods])
fig.suptitle(f"KorFin-ASC test {final['n_test']:,}건 (모델·설정은 dev에서만 선택, test 1회 평가)",
             x=0.01, ha="left", color=TEXT2, fontsize=10, y=1.02)
fig.savefig(OUT / "results.png")
plt.close(fig)

# 2) 판정 보류 트레이드오프 (dev 곡선 + 선택 임계값 + test 실측)
pts = [c for c in curve if c["accuracy"] is not None]
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot([c["coverage"] for c in pts], [c["accuracy"] for c in pts], color=ACCENT, linewidth=2,
        marker="o", markersize=4)
d = cfg["dev_at_threshold"]
ab = final["abstain"]
ax.scatter([d["coverage"]], [d["accuracy"]], s=80, color=ACCENT, edgecolor="white", linewidth=2, zorder=3)
ax.annotate(f"선택 임계값 {cfg['threshold']} (dev)\n커버리지 {d['coverage']:.1%}, 정확도 {d['accuracy']:.1%}",
            (d["coverage"], d["accuracy"]), xytext=(10, 60), textcoords="offset points", color=TEXT, ha="center",
            fontsize=10, arrowprops=dict(arrowstyle="-", color=TEXT2))
ax.scatter([ab["coverage"]], [ab["accuracy_answered"]], s=80, marker="D", color="white",
           edgecolor=TEXT, linewidth=1.5, zorder=3)
ax.annotate(f"같은 임계값의 test 실측\n커버리지 {ab['coverage']:.1%}, 정확도 {ab['accuracy_answered']:.1%}",
            (ab["coverage"], ab["accuracy_answered"]), xytext=(-185, -42), textcoords="offset points",
            color=TEXT, fontsize=10, arrowprops=dict(arrowstyle="-", color=TEXT2))
ax.set_xlabel("커버리지 (판정한 샘플 비율)")
ax.set_ylabel("판정한 샘플의 정확도")
ax.set_title("판정 보류 임계값에 따른 커버리지-정확도 (dev 곡선)", loc="left", color=TEXT, fontsize=12)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.grid(color=GRID, linewidth=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.savefig(OUT / "abstain_tradeoff.png")
plt.close(fig)
print("saved", sorted(p.name for p in OUT.glob("*.png")))
