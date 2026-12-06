"""python -m newsent.cli 삼성전자 [--file headlines.txt] [--limit 30] [--json]"""
from __future__ import annotations

import argparse
import json
import os
import warnings
import sys

from . import ABSTAIN, LABELS
from .news import fetch_google_news, read_lines
from .service import Analyzer

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
warnings.filterwarnings("ignore")

KO = {"POSITIVE": "긍정", "NEUTRAL": "중립", "NEGATIVE": "부정", ABSTAIN: "판정보류",
      "NOT_MENTIONED": "대상 미언급"}


def render(report: dict) -> str:
    s = report["summary"]
    lines = [f"[{report['target']}] 헤드라인 {s['total_headlines']}건 중 대상 언급 {s['mentioned']}건",
             "  " + " / ".join(f"{KO[k]} {v}" for k, v in s["counts"].items())
             + (f"  (순논조 {s['net_tone']:+.2f})" if s["net_tone"] is not None else ""), ""]
    order = {l: i for i, l in enumerate(["NEGATIVE", "POSITIVE", "NEUTRAL", ABSTAIN, "NOT_MENTIONED"])}
    for it in sorted(report["items"], key=lambda x: (order[x["label"]], -x["confidence"])):
        conf = f"{it['confidence']:.2f}" if it["label"] != "NOT_MENTIONED" else "  - "
        lines.append(f"  {KO[it['label']]:<6} {conf}  {it['title']}" + (f"  ({it['source']})" if it["source"] else ""))
    lines += ["", "※ " + report["disclaimer"]]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="대상 기업 관점의 뉴스 헤드라인 감정 요약")
    ap.add_argument("target")
    ap.add_argument("--file", help="헤드라인 텍스트 파일(한 줄에 하나). 없으면 Google News RSS 조회")
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    heads = read_lines(a.file) if a.file else fetch_google_news(a.target, a.limit)
    report = Analyzer().analyze(a.target, heads)
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1) if a.json else render(report))


if __name__ == "__main__":
    main()
