import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.data.eda_scan import (_near_duplicate_pairs, _verification_thumbnail, _verification_color_thumbnail,
                               _verify_near_duplicate_candidates)
from src.data.manifest import _group_records


RATIOS = (0.70, 0.15, 0.15)


def _sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _record(root, name, label, *, sha=None, phash=1):
    return {"path": str(root / label / f"{name}.png"), "label": label,
            "sha256": sha or _sha(name), "phash": phash, "size": [32, 32]}


def _edge(left, right, distance=1):
    return {"path_a": left["path"], "path_b": right["path"], "distance": distance}


def _group(root, records, pairs=(), classes=None, seed=42):
    labels = classes or sorted({item["label"] for item in records})
    mapping = {name: index for index, name in enumerate(labels)}
    return _group_records({"records": records, "near_duplicate_pairs": list(pairs)},
                          root, mapping, seed, RATIOS)


def test_exact_duplicate_same_label_is_one_indivisible_group(tmp_path):
    duplicate_sha = _sha("identical bytes")
    records = [_record(tmp_path, "copy_a", "class_a", sha=duplicate_sha),
               _record(tmp_path, "copy_b", "class_a", sha=duplicate_sha)]
    records += [_record(tmp_path, f"unique_{i}", "class_a") for i in range(8)]
    rows, _, _, audit = _group(tmp_path, records)
    duplicates = [row for row in rows if row["sha256"] == duplicate_sha]
    assert len(duplicates) == 2
    assert len({row["split"] for row in duplicates}) == 1
    assert len({row["group_id"] for row in duplicates}) == 1
    assert audit["summary"]["exact_conflicting_groups"] == 0


def test_exact_duplicate_different_labels_is_quarantined_without_relabeling(tmp_path):
    duplicate_sha = _sha("same bytes, conflicting source labels")
    records = [_record(tmp_path, "apple_copy", "apple", sha=duplicate_sha),
               _record(tmp_path, "tomato_copy", "tomato", sha=duplicate_sha)]
    records += [_record(tmp_path, f"a_{i}", "apple") for i in range(5)]
    records += [_record(tmp_path, f"t_{i}", "tomato") for i in range(5)]
    rows, _, _, audit = _group(tmp_path, records)
    assert not any(row["sha256"] == duplicate_sha for row in rows)
    assert {entry["label"] for entry in audit["quarantined_samples"]
            if entry["sha256"] == duplicate_sha} == {"apple", "tomato"}
    assert audit["exact_conflicts"][0]["action"] == "quarantined_all_records_without_relabeling"


def test_near_duplicate_same_label_is_kept_together_or_quarantined(tmp_path):
    records = [_record(tmp_path, f"sample_{i}", "class_a", phash=100 + i * 100)
               for i in range(8)]
    records[0]["phash"] = 0
    records[1]["phash"] = 1
    rows, _, _, audit = _group(tmp_path, records, [_edge(records[0], records[1])])
    by_sha = {row["sha256"]: row for row in rows}
    if records[0]["sha256"] in by_sha and records[1]["sha256"] in by_sha:
        assert by_sha[records[0]["sha256"]]["split"] == by_sha[records[1]["sha256"]]["split"]
        assert by_sha[records[0]["sha256"]]["group_id"] == by_sha[records[1]["sha256"]]["group_id"]
    else:
        excluded = {row["sha256"] for row in audit["quarantined_samples"]}
        assert {records[0]["sha256"], records[1]["sha256"]}.issubset(excluded)


def test_near_duplicate_different_labels_is_quarantined_and_audited(tmp_path):
    left = _record(tmp_path, "apple", "apple", phash=0)
    right = _record(tmp_path, "tomato", "tomato", phash=1)
    records = [left, right]
    records += [_record(tmp_path, f"a_{i}", "apple", phash=1000 + i * 100) for i in range(5)]
    records += [_record(tmp_path, f"t_{i}", "tomato", phash=3000 + i * 100) for i in range(5)]
    rows, _, _, audit = _group(tmp_path, records, [_edge(left, right)])
    assert left["sha256"] not in {row["sha256"] for row in rows}
    assert right["sha256"] not in {row["sha256"] for row in rows}
    assert "verified_duplicate_conflicting_labels" in audit["near_pair_quarantine"][0]["reason"]
    assert not Path(audit["near_pair_quarantine"][0]["path_a"]).is_absolute()
    assert not Path(audit["near_pair_quarantine"][0]["path_b"]).is_absolute()


def _visual_record(root, name, label, image, phash=0):
    buffer = root / f"{name}_source.png"
    image.save(buffer)
    return {"path": str(buffer), "label": label, "sha256": _sha(name), "phash": phash,
            "verification_thumbnail": _verification_thumbnail(image),
            "verification_color_thumbnail": _verification_color_thumbnail(image), "size": list(image.size)}


def test_similar_but_visibly_different_images_are_not_verified_as_duplicates(tmp_path):
    first = Image.new("L", (64, 64), 110)
    draw = ImageDraw.Draw(first)
    draw.ellipse((12, 8, 49, 57), fill=145)
    second = Image.new("L", (64, 64), 110)
    draw = ImageDraw.Draw(second)
    draw.rectangle((7, 15, 57, 47), fill=145)
    a = _visual_record(tmp_path, "leaf_oval", "class_a", first)
    b = _visual_record(tmp_path, "leaf_rect", "class_a", second)
    result = _verify_near_duplicate_candidates([a, b], logger=None)
    assert result["counts"]["candidates"] == 1
    assert result["counts"]["verified"] == 0
    assert result["counts"]["rejected"] == 1


def test_transformed_duplicate_is_verified_under_flip_and_small_brightness_change(tmp_path):
    original = Image.new("L", (64, 64), 80)
    draw = ImageDraw.Draw(original)
    draw.ellipse((13, 6, 48, 59), fill=170)
    draw.line((30, 10, 30, 56), fill=220, width=3)
    transformed = original.transpose(Image.Transpose.FLIP_LEFT_RIGHT).point(lambda value: min(255, value + 2))
    a = _visual_record(tmp_path, "leaf", "class_a", original)
    b = _visual_record(tmp_path, "leaf_flip_bright", "class_a", transformed, phash=1)
    result = _verify_near_duplicate_candidates([a, b], logger=None)
    assert result["counts"]["verified"] == 1
    assert result["verified_pairs"][0]["ssim"] >= 0.985
    assert result["verified_pairs"][0]["mae_gray_0_255"] <= 4


def test_grayscale_similar_but_color_distinct_images_are_not_verified(tmp_path):
    red_luma = Image.new("RGB", (64, 64), (85, 0, 0))
    green_luma = Image.new("RGB", (64, 64), (0, 35, 0))
    a = _visual_record(tmp_path, "red", "class_a", red_luma)
    b = _visual_record(tmp_path, "green", "class_a", green_luma, phash=1)
    result = _verify_near_duplicate_candidates([a, b], logger=None)
    assert result["counts"]["verified"] == 0
    assert result["counts"]["rejected"] == 1


def test_conflicting_label_requires_verified_visual_match_before_quarantine(tmp_path):
    image = Image.new("L", (64, 64), 100)
    ImageDraw.Draw(image).ellipse((10, 10, 50, 50), fill=160)
    a = _visual_record(tmp_path, "same_leaf_a", "apple", image)
    b = _visual_record(tmp_path, "same_leaf_b", "tomato", image.copy(), phash=1)
    result = _verify_near_duplicate_candidates([a, b], logger=None)
    assert result["counts"]["verified"] == 1
    rows, _, _, audit = _group(tmp_path, [a, b] +
        [_record(tmp_path, f"a{i}", "apple") for i in range(5)] +
        [_record(tmp_path, f"t{i}", "tomato") for i in range(5)],
        [{"path_a": a["path"], "path_b": b["path"], "distance": 1, "ssim": 1.0,
          "mae_gray_0_255": 0.0}])
    assert _sha("same_leaf_a") not in {row["sha256"] for row in rows}
    assert "verified_duplicate_conflicting_labels" in audit["near_pair_quarantine"][0]["reason"]


def test_verifier_boundary_has_verified_uncertain_and_rejected_outcomes(tmp_path):
    images = [Image.new("L", (64, 64), value) for value in (80, 84, 90, 100)]
    records = [_visual_record(tmp_path, f"level_{index}", "class_a", image, phash=0)
               for index, image in enumerate(images)]
    # These pairs exercise exact threshold, the review band, and a clear reject.
    result = _verify_near_duplicate_candidates(records[:2], logger=None)
    assert result["counts"]["verified"] == 1
    uncertain = _verify_near_duplicate_candidates([records[0], records[2]], logger=None)
    assert uncertain["counts"]["uncertain"] == 1
    rejected = _verify_near_duplicate_candidates([records[0], records[3]], logger=None)
    assert rejected["counts"]["rejected"] == 1


def test_near_hash_chain_reports_direct_pairs_without_transitive_component(tmp_path):
    records = [_record(tmp_path, "a", "class_a", phash=0),
               _record(tmp_path, "b", "class_a", phash=1),
               _record(tmp_path, "c", "class_a", phash=3)]
    pairs = _near_duplicate_pairs(records, max_hamming=1)
    paths = {(Path(records[pair["left"]]["path"]).stem,
              Path(records[pair["right"]]["path"]).stem) for pair in pairs}
    assert paths == {("a", "b"), ("b", "c")}
    assert not any(pair == ("a", "c") for pair in paths)
    rows, _, _, _ = _group(tmp_path, records,
                           [_edge(records[0], records[1]), _edge(records[1], records[2])])
    retained_hashes = {row["sha256"] for row in rows}
    if len(retained_hashes) == 3:
        assert len({row["group_id"] for row in rows}) == 1


def test_unverified_hash_candidate_does_not_quarantine_or_bind_split(tmp_path):
    left = _record(tmp_path, "a", "class_a", phash=0)
    right = _record(tmp_path, "b", "class_b", phash=1)
    records = [left, right]
    records += [_record(tmp_path, f"a{i}", "class_a", phash=100 + i * 100) for i in range(5)]
    records += [_record(tmp_path, f"b{i}", "class_b", phash=2000 + i * 100) for i in range(5)]
    # Raw first-stage aHash candidate is intentionally passed only as an audit
    # sample; _group_records consumes verified_duplicate_pairs exclusively.
    result = {"records": records, "near_duplicate_pairs": [],
              "near_duplicate_candidate_count": 1,
              "near_verification_counts": {"candidates": 1, "verified": 0,
                  "uncertain": 0, "rejected": 1},
              "near_uncertain_pair_samples": [], "near_rejected_pair_samples": [],
              "near_verification": {"algorithm_version": 2}}
    rows, _, _, audit = _group_records(result, tmp_path,
        {"class_a": 0, "class_b": 1}, seed=42, ratios=RATIOS)
    assert {left["sha256"], right["sha256"]}.issubset({row["sha256"] for row in rows})
    assert audit["summary"]["near_candidate_pairs"] == 1
    assert audit["summary"]["near_verified_pairs"] == 0
    assert audit["summary"]["near_conflicting_label_pairs"] == 0
    assert audit["near_pair_quarantine"] == []


def test_verified_chain_propagates_cross_label_quarantine_through_component(tmp_path):
    left = _record(tmp_path, "left", "apple", phash=0)
    middle = _record(tmp_path, "middle", "apple", phash=1)
    right = _record(tmp_path, "right", "tomato", phash=3)
    records = [left, middle, right]
    records += [_record(tmp_path, f"a{i}", "apple") for i in range(5)]
    records += [_record(tmp_path, f"t{i}", "tomato") for i in range(5)]
    verified_edges = [_edge(left, middle), _edge(middle, right)]
    rows, _, _, audit = _group(tmp_path, records, verified_edges)
    kept = {row["sha256"] for row in rows}
    assert not {left["sha256"], middle["sha256"], right["sha256"]}.intersection(kept)
    assert len(audit["near_pair_quarantine"]) == 2
    quarantined = {sample["sha256"] for sample in audit["quarantined_samples"]}
    assert {left["sha256"], middle["sha256"], right["sha256"]}.issubset(quarantined)


def test_six_band_index_finds_every_candidate_with_five_distributed_bit_changes():
    left = {"sha256": _sha("left"), "phash": 0}
    # One bit differs in each of the first five 11/10-bit bands. A four-band
    # 16-bit index can miss this pair because every one of its bands changes.
    right = {"sha256": _sha("right"), "phash": sum(1 << bit for bit in (1, 17, 23, 34, 45))}
    pairs = _near_duplicate_pairs([left, right], max_hamming=5)
    assert pairs == [{"left": 0, "right": 1, "distance": 5}]

def test_multiclass_chain_is_quarantined_by_direct_edges_without_class_merging(tmp_path):
    class_names = [f"class_{i:02d}" for i in range(38)]
    gray = [i ^ (i >> 1) for i in range(38)]
    linked = [_record(tmp_path, f"linked_{i}", label, phash=gray[i])
              for i, label in enumerate(class_names)]
    records = list(linked)
    for label in class_names:
        records.extend(_record(tmp_path, f"independent_{label}_{i}", label, phash=10_000 + i * 10)
                       for i in range(5))
    edges = [_edge(linked[i], linked[i + 1]) for i in range(len(linked) - 1)]
    rows, _, _, audit = _group(tmp_path, records, edges, classes=class_names)
    assert {row["label"] for row in rows} == set(class_names)
    quarantined = {item["path"] for item in audit["quarantined_samples"]}
    linked_paths = {Path(item["path"]).resolve().relative_to(tmp_path.resolve()).as_posix()
                    for item in linked}
    assert linked_paths.issubset(quarantined)
    assert audit["summary"]["near_conflicting_label_pairs"] == 37
    assert audit["summary"]["quarantined_sample_count"] == 38


def test_split_is_deterministic_and_exact_hash_never_crosses_splits(tmp_path):
    records = []
    for index in range(30):
        label = "class_a" if index < 15 else "class_b"
        records.append(_record(tmp_path, f"unique_{index}", label, phash=10_000 + index * 100))
    duplicate_sha = _sha("exact pair")
    records.extend([_record(tmp_path, "duplicate_1", "class_a", sha=duplicate_sha),
                    _record(tmp_path, "duplicate_2", "class_a", sha=duplicate_sha)])
    first = _group(tmp_path, records)
    second = _group(tmp_path, records)
    assert first[:3] == second[:3]
    rows = first[0]
    for sha in {row["sha256"] for row in rows}:
        assert len({row["split"] for row in rows if row["sha256"] == sha}) == 1
    exact_splits = {row["split"] for row in rows if row["sha256"] == duplicate_sha}
    assert len(exact_splits) == 1
