"""뉴스 헤드라인 수집.

Google News RSS는 개인적·비상업적 피드 리더 용도로만 허용된다(피드 저작권 고지).
따라서 실행 시 제목만 조회해 분석하고 저장/재배포하지 않는다.
"""
from __future__ import annotations

import re
import urllib.parse
from dataclasses import dataclass

RSS = "https://news.google.com/rss/search?q={q}&hl=ko&gl=KR&ceid=KR:ko"
# 뉴스가 아닌 블로그 글 (제목 끝 플랫폼 표기가 대상 언급으로 오인될 수 있음)
NON_NEWS = re.compile(r"\s*:\s*(네이버 블로그|티스토리|브런치스토리)\s*$")


@dataclass
class Headline:
    title: str
    source: str = ""
    link: str = ""
    published: str = ""


def split_source(title: str) -> tuple[str, str]:
    """'제목 - 언론사' 형태에서 언론사를 분리한다."""
    m = re.match(r"^(.*)\s+-\s+([^-]{1,40})$", title.strip())
    return (m.group(1).strip(), m.group(2).strip()) if m else (title.strip(), "")


def fetch_google_news(query: str, limit: int = 30, timeout: int = 15) -> list[Headline]:
    """검색어는 정식명. 별칭 기사는 정식명 검색 결과에 섞여 오는 것만 잡는다(추가 검색은 하지 않음)."""
    import urllib.request

    import feedparser

    url = RSS.format(q=urllib.parse.quote(f'"{query}"'))
    req = urllib.request.Request(url, headers={"User-Agent": "newsent/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        feed = feedparser.parse(resp.read())
    out, seen = [], set()
    for e in feed.entries:
        title, source = split_source(e.get("title", ""))
        if NON_NEWS.search(title):
            continue
        if not title or title in seen:  # 같은 기사 중복 송고 제거
            continue
        seen.add(title)
        out.append(Headline(title, source, e.get("link", ""), e.get("published", "")))
        if len(out) >= limit:
            break
    return out


def read_lines(path: str) -> list[Headline]:
    with open(path, encoding="utf-8-sig") as f:
        return [Headline(l.strip()) for l in f if l.strip()]
