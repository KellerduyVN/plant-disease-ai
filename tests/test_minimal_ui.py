from pathlib import Path

from app.config import PAGES


def test_minimal_ui_exposes_only_diagnosis_page():
    assert list(PAGES) == ["detection"]


def test_diagnosis_page_does_not_render_treatment_or_botanical_advice():
    source = Path("app/pages/detection.py").read_text(encoding="utf-8")
    forbidden = ("get_disease_info", "botanical", "treatment", "cách chữa")
    assert not any(term in source.lower() for term in forbidden)
