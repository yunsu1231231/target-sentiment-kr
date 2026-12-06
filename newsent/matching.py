"""헤드라인에서 대상 기업 언급 찾기 (정식명 + 보수적 별칭).

경계 규칙
- 앞이 한글이면 제외: '대한전선'의 '한전'
- 뒤가 영문이면 제외: '한전KPS'(별도 기업)
- 뒤가 '그룹'이면 제외: '현대차그룹'(그룹 뉴스는 개별 기업 뉴스가 아님)
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

ALIAS_PATH = Path(__file__).resolve().parent.parent / "config" / "aliases.json"


@lru_cache(maxsize=1)
def load_aliases() -> dict[str, list[str]]:
    if not ALIAS_PATH.exists():
        return {}
    return {k: v for k, v in json.loads(ALIAS_PATH.read_text(encoding="utf-8")).items()
            if not k.startswith("_")}


def find_mention(title: str, target: str, aliases: dict[str, list[str]] | None = None) -> str | None:
    """제목에 등장한 대상의 표기(정식명 또는 별칭)를 반환. 없으면 None."""
    aliases = load_aliases() if aliases is None else aliases
    # 긴 이름부터 검사해 'SK하닉'이 '하닉'보다 먼저 잡히게 한다
    for name in sorted([target] + aliases.get(target, []), key=len, reverse=True):
        pat = rf"(?<![가-힣]){re.escape(name)}(?![A-Za-z]|그룹)"
        if re.search(pat, title):
            return name
    return None
