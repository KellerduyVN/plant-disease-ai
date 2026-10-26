import json
from pathlib import Path

import pytest
from PIL import Image

from scripts.audit_near_duplicates import (
    load_audit, main, recompute_from_cache, sample_audit, write_contact_sheets,
)


def _pair(a, b, la="Apple___healthy", lb="Apple___healthy", status="uncertain"):
    return {"path_a": a, "path_b": b, "label_a": la, "label_b": lb,
            "distance": 3, "ssim": 0.97, "mae_gray_0_255": 6.4,
            "mae_rgb_0_255": 11.2, "status": status}


def _payload():
    return {"status": "REVIEW_REQUIRED", "dataset_fingerprint": "f" * 64,
            "candidate_count": 5, "counts": {"verified": 1, "uncertain": 2, "rejected": 2},
            "verification": {"algorithm_version": 2},
            "verified_pair_sample": [_pair("a/one.png", "a/two.png", status="verified")],
            "uncertain_pair_sample": [_pair("a/three.png", "b/four.png")],
            "rejected_pair_sample": [_pair("a/five.png", "b/six.png", status="rejected")],
            "samples_are_not_exhaustive": True}


def test_sampling_reports_counts_without_changing_review_status():
    result = sample_audit(_payload(), sample_size=1)
    assert result["status"] == "REVIEW_REQUIRED"
    assert result["candidate_count"] == 5
    assert len(result["samples"]["verified"]) == 1
    assert len(result["samples"]["uncertain_same_label"]) == 1


def test_old_capped_audit_refuses_exhaustive_claim():
    with pytest.raises(ValueError, match="UNCERTAIN_PAIRS_INCOMPLETE"):
        sample_audit(_payload(), all_uncertain=True)


def test_complete_audit_stratifies_uncertain_by_label():
    payload = _payload()
    payload["uncertain_pairs_complete"] = True
    payload["uncertain_pairs"] = [
        *[_pair(f"Apple/{i}a.png", f"Apple/{i}b.png") for i in range(1477)],
        *[_pair(f"Apple/{i}x.png", f"Tomato/{i}y.png", "Apple___healthy", "Tomato___healthy")
          for i in range(103)],
    ]
    result = sample_audit(payload, all_uncertain=True)
    assert len(result["samples"]["uncertain_same_label"]) == 1477
    assert len(result["samples"]["uncertain_cross_label"]) == 103
    assert sum(result["included_records_by_category"][key] for key in
               ("uncertain_same_label", "uncertain_cross_label")) == 1580
    assert result["source_samples_exhaustive"] is True
    assert result["status"] == "REVIEW_REQUIRED"


def test_review_bundle_can_be_reused_for_cross_label_export(tmp_path):
    from scripts.audit_near_duplicates import load_audit

    source, output = tmp_path / "complete.json", tmp_path / "cross.json"
    payload = _payload()
    payload["uncertain_pairs_complete"] = True
    payload["uncertain_pairs"] = [
        _pair("Apple/a.png", "Tomato/b.png", "Apple", "Tomato")]
    source.write_text(json.dumps(payload), encoding="utf-8")
    assert main(["--input", str(source), "--output", str(output), "--all-uncertain"]) == 0
    reusable = load_audit(output)
    assert reusable["uncertain_pairs_complete"] is True
    assert len(reusable["samples"]["uncertain_cross_label"]) == 1
    cross_only = sample_audit(reusable, all_uncertain=True)
    assert len(cross_only["samples"]["uncertain_cross_label"]) == 1


def test_audit_cli_writes_sampled_review_bundle(tmp_path):
    source, output = tmp_path / "near_duplicate_audit.json", tmp_path / "audit_sample.json"
    source.write_text(json.dumps(_payload()), encoding="utf-8")
    assert main(["--input", str(source), "--output", str(output), "--sample-size", "1"]) == 0
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert "does not approve" in saved["release_note"]


def test_audit_rejects_absolute_or_parent_relative_paths(tmp_path):
    payload = _payload()
    payload["uncertain_pair_sample"][0]["path_a"] = "../outside.png"
    source = tmp_path / "bad.json"
    source.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="portable and relative"):
        load_audit(source)


def test_recompute_requires_cache_hit_and_emits_relative_exhaustive_pairs(tmp_path, monkeypatch):
    from src.data import eda_scan

    root = tmp_path / "color"
    root.mkdir()
    monkeypatch.setattr(eda_scan, "fast_inventory", lambda *args, **kwargs: {"status": "ok", "root": str(root)})
    def fake_deep_scan(inventory, **kwargs):
        assert kwargs["require_cache_hit"] is True
        assert kwargs["collect_all_uncertain"] is True
        pair = {"path_a": str(root / "Apple" / "a.png"), "path_b": str(root / "Tomato" / "b.png"),
                "label_a": "Apple", "label_b": "Tomato", "distance": 2, "ssim": .97,
                "mae_gray_0_255": 5, "mae_rgb_0_255": 8}
        return {"cache_status": "hit", "dataset_fingerprint": "a" * 64,
                "near_duplicate_candidate_count": 1,
                "near_verification_counts": {"verified": 0, "uncertain": 1, "rejected": 0},
                "near_verification": {}, "near_duplicate_pairs": [],
                "near_uncertain_pair_samples_by_label": {"same_label": [], "cross_label": [pair]},
                "near_uncertain_pair_samples": [pair], "near_uncertain_pairs_all": [pair],
                "near_rejected_pair_samples": []}
    monkeypatch.setattr(eda_scan, "deep_scan", fake_deep_scan)
    payload = recompute_from_cache(root, "cache.json", "source@v1", expected_fingerprint="a" * 64)
    assert payload["uncertain_pairs_complete"] is True
    assert payload["uncertain_pairs"][0]["path_a"] == "Apple/a.png"
    assert payload["uncertain_cross_label_pair_sample"][0]["path_b"] == "Tomato/b.png"
    assert payload["status"] == "REVIEW_REQUIRED"
    with pytest.raises(ValueError, match="DATASET_FINGERPRINT_MISMATCH"):
        recompute_from_cache(root, "cache.json", "source@v1", expected_fingerprint="b" * 64)


def _make_deep_cache(root, cache_path, source_id):
    from src.data import eda_scan

    folder = root / "Apple___healthy"
    folder.mkdir(parents=True)
    Image.new("RGB", (32, 32), "green").save(folder / "leaf.png")
    inventory = eda_scan.fast_inventory(root, logger=None)
    result = eda_scan.deep_scan(inventory, logger=None, cache_path=cache_path,
                                cache_source_id=source_id)
    assert result["cache_status"] == "miss"
    return result


def test_cli_accepts_null_source_id_from_cache(tmp_path):
    root, cache = tmp_path / "color", tmp_path / "deep-cache.json"
    _make_deep_cache(root, cache, None)
    output = tmp_path / "audit.json"
    assert main(["--recompute-from-cache", "--dataset-root", str(root), "--cache", str(cache),
                 "--output", str(output), "--all-uncertain"]) == 0
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["cache_source_id"] is None
    assert saved["uncertain_pairs_complete"] is True
    assert saved["status"] == "REVIEW_REQUIRED"


def test_cli_accepts_matching_non_null_source_id(tmp_path):
    root, cache = tmp_path / "color", tmp_path / "deep-cache.json"
    _make_deep_cache(root, cache, "abdallahalidev/plantvillage-dataset@v3")
    output = tmp_path / "audit.json"
    assert main(["--recompute-from-cache", "--dataset-root", str(root), "--cache", str(cache),
                 "--cache-source-id", "abdallahalidev/plantvillage-dataset@v3",
                 "--output", str(output), "--all-uncertain"]) == 0
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["cache_source_id"] == "abdallahalidev/plantvillage-dataset@v3"


def test_cli_rejects_mismatched_source_id_without_decode_fallback(tmp_path, monkeypatch):
    from src.data import eda_scan

    root, cache = tmp_path / "color", tmp_path / "deep-cache.json"
    _make_deep_cache(root, cache, "source@actual")
    monkeypatch.setattr(eda_scan.Image, "open",
                        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must not decode")))
    with pytest.raises(RuntimeError, match="COMPATIBLE_DEEP_CACHE_REQUIRED"):
        main(["--recompute-from-cache", "--dataset-root", str(root), "--cache", str(cache),
              "--cache-source-id", "source@wrong", "--output", str(tmp_path / "audit.json")])


def test_contact_sheets_are_paginated_and_category_selectable(tmp_path):
    root = tmp_path / "color"
    for label in ("Apple", "Tomato"):
        (root / label).mkdir(parents=True)
        for i in range(3):
            Image.new("RGB", (30, 25), (30 + i, 100, 40)).save(root / label / f"{i}.png")
    pairs = [_pair(f"Apple/{i}.png", f"Tomato/{i}.png", "Apple", "Tomato") for i in range(3)]
    sample = {"samples": {"uncertain_cross_label": pairs}}
    paths = write_contact_sheets(sample, root, tmp_path / "cross.png", page_size=2,
                                 categories=["uncertain_cross_label"])
    assert len(paths) == 2
    assert paths[0].name == "cross_page_001.png"
    assert paths[1].name == "cross_page_002.png"
    with Image.open(paths[0]) as image:
        assert image.size == (840, 752)
    with Image.open(paths[1]) as image:
        assert image.size == (840, 376)


def test_contact_sheet_rejects_path_escape(tmp_path):
    root = tmp_path / "color"
    root.mkdir()
    sample = {"samples": {"uncertain_cross_label": [_pair("../outside.png", "inside.png", "A", "B")]}}
    with pytest.raises(ValueError, match="escapes dataset root"):
        write_contact_sheets(sample, root, tmp_path / "bad.png", categories=["uncertain_cross_label"])
