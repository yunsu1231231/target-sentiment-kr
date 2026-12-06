import numpy as np

from newsent import ABSTAIN
from newsent.baselines import lexicon_predict, mark_target
from newsent.data import make_splits
from newsent.features import target_token_mask
from newsent.metrics import evaluate
from newsent.news import split_source
from newsent.service import Judgement, decide, summarize


def test_group_split_has_no_sentence_overlap():
    import pandas as pd

    df = pd.DataFrame({"sent_id": [str(i // 2) for i in range(200)]})
    s = make_splits(df, seed=1)
    a, b, c = map(set, (s["train"], s["dev"], s["test"]))
    assert not (a & b or a & c or b & c)
    assert a | b | c == set(df["sent_id"])


def test_target_token_mask_covers_all_mentions():
    text = "삼성물산은 삼성전자와 삼성물산"
    offsets = [(0, 0), (0, 2), (2, 4), (4, 5), (6, 10), (10, 11), (12, 16), (0, 0)]
    m = target_token_mask(offsets, text, "삼성물산")
    assert m.tolist() == [False, True, True, False, False, False, True, False]
    assert not target_token_mask(offsets, text, "LG").any()


def test_mark_target_replaces_mention():
    assert "＠대상＠" in mark_target("A사가 B사를 인수", "A사")
    assert mark_target("무관한 문장", "C사").startswith(" ＠대상＠ ")


def test_lexicon():
    assert lexicon_predict("영업이익 급등") == "POSITIVE"
    assert lexicon_predict("적자 전환 우려") == "NEGATIVE"
    assert lexicon_predict("주주총회 개최") == "NEUTRAL"


def test_evaluate_with_abstain():
    r = evaluate(["POSITIVE", "NEGATIVE", "NEUTRAL", "POSITIVE"],
                 ["POSITIVE", ABSTAIN, "NEUTRAL", "NEGATIVE"], [True, False, False, True])
    assert r["coverage"] == 0.75
    assert abs(r["accuracy"] - 2 / 3) < 1e-3
    assert r["accuracy_conflict"] == 0.5


def test_decide_threshold():
    assert decide(np.array([0.1, 0.2, 0.7]), 0.6) == ("POSITIVE", 0.7)
    assert decide(np.array([0.3, 0.3, 0.4]), 0.6)[0] == ABSTAIN


def test_summarize_excludes_not_mentioned():
    items = [Judgement("a", "X", "POSITIVE", 0.9, {}), Judgement("b", "X", "NEGATIVE", 0.8, {}),
             Judgement("c", "X", "POSITIVE", 0.9, {}), Judgement("d", "X", "NOT_MENTIONED", 0, {}),
             Judgement("e", "X", ABSTAIN, 0.4, {})]
    s = summarize(items)
    assert s["mentioned"] == 4 and s["not_mentioned"] == 1
    assert s["net_tone"] == round(1 / 3, 3)


def test_split_source():
    assert split_source("삼성전자 실적 개선 - 연합뉴스") == ("삼성전자 실적 개선", "연합뉴스")
    assert split_source("제목만") == ("제목만", "")


def test_find_mention_aliases_and_boundaries():
    from newsent.matching import find_mention

    al = {"한국전력": ["한전"], "현대자동차": ["현대차"], "SK하이닉스": ["하이닉스", "SK하닉", "하닉"],
          "카카오": []}
    assert find_mention("엑셈, 한전 사업 수주", "한국전력", al) == "한전"
    assert find_mention("대한전선 수주 확대", "한국전력", al) is None      # 앞 글자 한글
    assert find_mention("한전KPS 실적 발표", "한국전력", al) is None       # 다른 기업
    assert find_mention("현대차그룹 인사 단행", "현대자동차", al) is None   # 그룹 뉴스
    assert find_mention("현대차, 中서 승부수", "현대자동차", al) == "현대차"
    assert find_mention("SK하닉 순매수 1위", "SK하이닉스", al) == "SK하닉"  # 긴 별칭 우선
    assert find_mention("'AI카카오'는 없다", "카카오", al) == "카카오"
