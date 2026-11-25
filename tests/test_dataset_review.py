from __future__ import annotations

import hashlib
import json
import sqlite3

import pytest

from app.services.dataset_review import ReviewStore
from app.pages.dataset_review import _priority


def _pair(*, touches_test: bool = False, seed: bytes = b"review pair") -> dict[str, object]:
    return {
        "pair_id": hashlib.sha256(seed).hexdigest(),
        "touches_test": touches_test,
        "reviewable": not touches_test,
        "risk_tier": "standard",
        "similarity_band": "within_uncertain",
        "cross_split": False,
        "cross_label": False,
        "quarantined_endpoint": False,
    }


def test_review_decisions_persist_and_append_history(tmp_path):
    database = tmp_path / "review.sqlite3"
    pair = _pair()

    first_store = ReviewStore(database)
    first = first_store.save_decision(pair, "duplicate", "Người review", "Cùng hình sau xoay.")
    assert first["revision"] == 1
    assert first_store.verify_history() == (True, None)

    reopened_store = ReviewStore(database)
    second = reopened_store.save_decision(pair, "needs_more_review", "Người review", "Cần người thứ hai xem.")
    assert second["revision"] == 2
    assert reopened_store.current_decisions()[pair["pair_id"]]["decision"] == "needs_more_review"
    assert [event["revision"] for event in reopened_store.history(pair["pair_id"])] == [2, 1]
    assert reopened_store.verify_history() == (True, None)


def test_test_split_pair_cannot_be_saved(tmp_path):
    store = ReviewStore(tmp_path / "review.sqlite3")
    with pytest.raises(ValueError, match="test split"):
        store.save_decision(_pair(touches_test=True), "duplicate", "Reviewer")
    assert store.history() == []


def test_suspected_mislabel_requires_a_reason(tmp_path):
    store = ReviewStore(tmp_path / "review.sqlite3")
    with pytest.raises(ValueError, match="Cần ghi lý do"):
        store.save_decision(_pair(), "suspected_mislabeled", "Reviewer")
    saved = store.save_decision(_pair(), "suspected_mislabeled", "Reviewer", "Hình thể không khớp nhãn.")
    assert saved["decision"] == "suspected_mislabeled"


def test_review_history_is_append_only(tmp_path):
    database = tmp_path / "review.sqlite3"
    store = ReviewStore(database)
    event = store.save_decision(_pair(), "not_duplicate", "Reviewer")
    with sqlite3.connect(database) as connection:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute("DELETE FROM review_history WHERE event_id = ?", (event["event_id"],))


def test_summary_separates_final_decisions_from_follow_up(tmp_path):
    store = ReviewStore(tmp_path / "review.sqlite3")
    final = _pair(seed=b"final")
    more = _pair(seed=b"more")
    suspected = _pair(seed=b"suspected")
    pending = _pair(seed=b"pending")
    held_test = _pair(touches_test=True, seed=b"test")

    store.save_decision(final, "duplicate", "Reviewer")
    store.save_decision(more, "needs_more_review", "Reviewer")
    store.save_decision(suspected, "suspected_mislabeled", "Reviewer", "Needs custodian review.")
    summary = json.loads(store.export_summary([final, more, suspected, pending, held_test]))

    assert summary["reviewed"] == 3
    assert summary["finalized"] == 1
    assert summary["needs_followup"] == 4
    assert summary["pending"] == 2
    assert summary["pending_restricted_test"] == 1


def test_cross_label_pairs_precede_other_strata():
    base = {
        "cross_label": True,
        "cross_split": True,
        "quarantined_endpoint": False,
        "similarity_thresholds_met": 0,
        "ssim": 0.0,
        "mae_gray_0_255": 255.0,
        "mae_rgb_0_255": 255.0,
        "distance": 64,
        "pair_id": "a",
    }
    cross_label_split = dict(base)
    cross_label_same_split = dict(base, cross_split=False, pair_id="b")
    same_label_cross_split = dict(base, cross_label=False, pair_id="c")

    assert _priority(cross_label_split) < _priority(cross_label_same_split)
    assert _priority(cross_label_same_split) < _priority(same_label_cross_split)
