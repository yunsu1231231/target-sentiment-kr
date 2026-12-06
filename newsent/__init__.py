"""대상 기업별(Entity-level) 금융 뉴스 감정 분류."""

LABELS = ["NEGATIVE", "NEUTRAL", "POSITIVE"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ABSTAIN = "UNCERTAIN"
