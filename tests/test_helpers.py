"""Offline unit tests for deterministic helpers; no model download is needed."""
import importlib.util
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[1] / "nlp_models.py"


def load_module():
    spec = importlib.util.spec_from_file_location("travel_nlp_test", MODULE)
    module = importlib.util.module_from_spec(spec)
    # Test environment should install requirements.txt first.
    import sys
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_slot_hints_extract_date_and_budget():
    module = load_module()
    slots = module._extract_simple_slots(
        "Tìm khách sạn Đà Nẵng cuối tuần này, ngân sách khoảng 1.500.000đ."
    )
    assert "cuối tuần này" in slots["time_hints"]
    assert any("1.500.000đ" in item for item in slots["budget_hints"])


def test_empty_text_is_rejected():
    module = load_module()
    with pytest.raises(ValueError, match="review"):
        module.analyze_sentiment("   ")


def test_aspects_assign_clause_level_sentiment(monkeypatch):
    module = load_module()
    monkeypatch.setattr(module, "analyze_sentiment", lambda text: {"label": "positive", "score": 0.9})
    result = module.analyze_aspects("Phòng sạch sẽ, nhân viên thân thiện.")
    assert {item["aspect"] for item in result} == {"room", "service"}
    assert all(item["sentiment"] == "positive" for item in result)
