"""Local Transformers pipelines and lightweight travel-text helpers."""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

SENTIMENT_MODEL = "mr4/phobert-base-vi-sentiment-analysis"
ZERO_SHOT_MODEL = "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli"
NER_MODEL = "NlpHUST/ner-vietnamese-electra-base"

INTENT_LABELS = [
    "tìm khách sạn hoặc chỗ ở",
    "đặt tour hoặc hoạt động du lịch",
    "hỏi đường hoặc tìm địa điểm",
    "tìm nhà hàng hoặc quán ăn",
    "hỏi về phương tiện di chuyển",
    "hỏi thông tin du lịch khác",
]
TOPIC_LABELS = [
    "đồ ăn và nhà hàng",
    "chỗ ở và khách sạn",
    "giá cả và chi phí",
    "phương tiện và giao thông",
    "dịch vụ và nhân viên",
    "địa điểm tham quan và hoạt động",
    "thời tiết",
    "an toàn và vệ sinh",
]

# These aliases are used by the optional, keyword-based aspect demo.
ASPECT_KEYWORDS = {
    "food": ["đồ ăn", "món ăn", "bữa sáng", "nhà hàng", "food", "breakfast", "meal"],
    "room": ["phòng", "giường", "sạch sẽ", "room", "bed", "clean"],
    "service": ["dịch vụ", "nhân viên", "phục vụ", "service", "staff", "check-in"],
    "price": ["giá", "đắt", "rẻ", "chi phí", "price", "expensive", "cheap", "cost"],
    "transport": ["xe", "đưa đón", "giao thông", "tàu", "transport", "taxi", "bus", "airport"],
    "attractions": ["tham quan", "bãi biển", "địa điểm", "attraction", "beach", "sightseeing"],
}


def _device() -> int:
    """Use CUDA when the installed PyTorch build can see it; otherwise CPU."""
    try:
        import torch
        return 0 if torch.cuda.is_available() else -1
    except Exception:
        return -1


@lru_cache(maxsize=1)
def _pipeline(*args, **kwargs):
    # Keep deterministic helpers importable without the optional ML stack installed.
    from transformers import pipeline
    return pipeline(*args, **kwargs)


def get_sentiment_pipeline():
    # Public checkpoint downloads to the normal HF cache on first use.
    return _pipeline("text-classification", model=SENTIMENT_MODEL, device=_device())


@lru_cache(maxsize=1)
def get_zero_shot_pipeline():
    return _pipeline("zero-shot-classification", model=ZERO_SHOT_MODEL, device=_device())


@lru_cache(maxsize=1)
def get_ner_pipeline():
    return _pipeline(
        "token-classification", model=NER_MODEL,
        aggregation_strategy="simple", device=_device(),
    )


def _check_text(text: str, field_name: str = "text") -> str:
    text = text.strip()
    if not text:
        raise ValueError(f"Please enter {field_name}.")
    return text


def _segment_vietnamese(text: str) -> str:
    # PhoBERT uses word-segmented Vietnamese input.
    from pyvi import ViTokenizer
    return ViTokenizer.tokenize(text)


def analyze_sentiment(text: str) -> dict[str, Any]:
    """Predict one overall sentiment label for a Vietnamese review."""
    text = _check_text(text, "a review")
    result = get_sentiment_pipeline()(
        _segment_vietnamese(text), truncation=True, max_length=256
    )[0]
    return {"label": str(result["label"]), "score": float(result["score"])}


def classify_intent(text: str) -> dict[str, Any]:
    """Rank a fixed set of travel intents with zero-shot classification."""
    text = _check_text(text, "a travel request")
    result = get_zero_shot_pipeline()(
        text,
        candidate_labels=INTENT_LABELS,
        multi_label=False,
        hypothesis_template="Nhu cầu du lịch của người dùng là {}.",
    )
    return {"label": result["labels"][0], "score": float(result["scores"][0])}


def _extract_simple_slots(text: str) -> dict[str, list[str]]:
    """Small, readable patterns for common Vietnamese time/budget phrases."""
    amount = r"\d[\d.,]*(?:\s*(?:k|nghìn|triệu|tr|đ|vnd|usd|\$))"
    budget = re.findall(
        rf"(?i)(?:(?:dưới|trên|khoảng|tầm|tối đa|ngân sách(?: là)?)\s*{amount}|{amount})",
        text,
    )
    time_phrases = re.findall(
        r"(?i)\b(?:hôm nay|ngày mai|cuối tuần(?: này)?|tuần sau|tháng sau|"
        r"thứ\s*[2-7]|chủ nhật)\b|\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b|"
        r"\b\d{1,2}\s*(?:giờ|h)\b",
        text,
    )
    return {"budget_hints": list(dict.fromkeys(budget)), "time_hints": list(dict.fromkeys(time_phrases))}


def extract_entities(text: str) -> dict[str, Any]:
    """Return general NER spans plus heuristic date/budget hints."""
    text = _check_text(text, "a travel request")
    raw = get_ner_pipeline()(text[:1800], truncation=True)
    grouped: dict[str, list[str]] = {
        "locations": [], "people": [], "organizations": [], "other": []
    }
    for item in raw:
        label = str(item.get("entity_group", item.get("entity", "other"))).upper()
        word = str(item.get("word", "")).strip()
        if not word:
            continue
        if label in {"LOC", "LOCATION"}:
            key = "locations"
        elif label in {"PER", "PERSON"}:
            key = "people"
        elif label in {"ORG", "ORGANIZATION"}:
            key = "organizations"
        else:
            key = "other"
        if word not in grouped[key]:
            grouped[key].append(word)
    return {**grouped, **_extract_simple_slots(text)}


def detect_topics(text: str, threshold: float = 0.28) -> list[dict[str, Any]]:
    """Return topics whose multi-label zero-shot score passes threshold."""
    text = _check_text(text, "a review")
    result = get_zero_shot_pipeline()(
        text,
        candidate_labels=TOPIC_LABELS,
        multi_label=True,
        hypothesis_template="Đánh giá này nói về {}.",
    )
    return [
        {"topic": label, "score": float(score)}
        for label, score in zip(result["labels"], result["scores"])
        if float(score) >= threshold
    ]


def analyze_aspects(text: str) -> list[dict[str, Any]]:
    """A transparent aspect-based demo: match aspect keywords, score each clause.

    This is a heuristic, not a dedicated ABSA checkpoint. If one clause mentions
    several aspects, the same clause-level sentiment is assigned to each aspect.
    """
    text = _check_text(text, "a review")
    clauses = [c.strip(" ,") for c in re.split(r"(?i)[.!?;]+|\b(?:nhưng|but|however)\b", text) if c.strip(" ,")]
    results: list[dict[str, Any]] = []
    for clause in clauses:
        lowered = clause.lower()
        found = [
            aspect for aspect, keywords in ASPECT_KEYWORDS.items()
            if any(keyword in lowered for keyword in keywords)
        ]
        if not found:
            continue
        sentiment = analyze_sentiment(clause)
        for aspect in found:
            results.append({
                "aspect": aspect,
                "evidence": clause,
                "sentiment": sentiment["label"],
                "score": sentiment["score"],
            })
    return results
