"""Summarize, stratify, and visually audit real near-duplicate pairs without image bulk downloads."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


AUDIT_CATEGORIES = (
    "verified", "uncertain_same_label", "uncertain_cross_label", "rejected",
    "uncertain_unstratified",
)


def load_audit(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    required = {"dataset_fingerprint", "candidate_count", "counts", "verification"}
    if not isinstance(payload.get("samples"), dict):
        required |= {"verified_pair_sample", "rejected_pair_sample"}
    missing = required - payload.keys()
    if missing:
        raise ValueError(f"Near-duplicate audit is missing fields: {sorted(missing)}")
    for category, pairs in _pairs_by_category(payload).items():
        for pair in pairs:
            for key in ("path_a", "path_b"):
                value = Path(pair[key])
                if value.is_absolute() or ".." in value.parts or "\\" in pair[key]:
                    raise ValueError(f"Audit path is not portable and relative: {pair[key]}")
    return payload


def _pairs_by_category(payload):
    if isinstance(payload.get("samples"), dict):
        return {key: list(payload["samples"].get(key, [])) for key in AUDIT_CATEGORIES}
    verified = payload.get("verified_pair_sample", [])
    rejected = payload.get("rejected_pair_sample", [])
    uncertain_same = payload.get("uncertain_same_label_pair_sample")
    uncertain_cross = payload.get("uncertain_cross_label_pair_sample")
    uncertain_unknown = []
    if uncertain_same is None and uncertain_cross is None:
        # Backward compatibility: old audit stored a single capped list. Stratify
        # those rows by their labels, but never claim the incomplete list is full.
        uncertain_same, uncertain_cross = [], []
        for pair in payload.get("uncertain_pair_sample", []):
            label_a, label_b = pair.get("label_a"), pair.get("label_b")
            if label_a is None or label_b is None:
                uncertain_unknown.append(pair)
            elif label_a == label_b:
                uncertain_same.append(pair)
            else:
                uncertain_cross.append(pair)
    complete = (payload.get("uncertain_pairs_complete") is True
                or (payload.get("all_uncertain_included") is True
                    and payload.get("source_samples_exhaustive") is True))
    if complete:
        all_pairs = payload.get("uncertain_pairs")
        if not isinstance(all_pairs, list):
            raise ValueError("Audit declares uncertain pairs complete but omits uncertain_pairs")
        uncertain_same, uncertain_cross, uncertain_unknown = [], [], []
        for pair in all_pairs:
            if pair.get("label_a") == pair.get("label_b"):
                uncertain_same.append(pair)
            elif pair.get("label_a") is not None and pair.get("label_b") is not None:
                uncertain_cross.append(pair)
            else:
                uncertain_unknown.append(pair)
    return {"verified": verified or [], "uncertain_same_label": uncertain_same or [],
            "uncertain_cross_label": uncertain_cross or [], "rejected": rejected or [],
            "uncertain_unstratified": uncertain_unknown}


def sample_audit(payload, sample_size=50, *, all_uncertain=False):
    if sample_size < 0:
        raise ValueError("sample_size must be nonnegative")
    grouped = _pairs_by_category(payload)
    if all_uncertain and payload.get("uncertain_pairs_complete") is not True:
        uncertain_count = int(payload.get("counts", {}).get("uncertain", 0))
        stored = sum(len(grouped[key]) for key in (
            "uncertain_same_label", "uncertain_cross_label", "uncertain_unstratified"))
        raise ValueError(f"UNCERTAIN_PAIRS_INCOMPLETE: audit stores {stored} of {uncertain_count} uncertain pairs; "
                         "recompute from the compatible deep-scan cache before claiming exhaustive review.")
    samples = {}
    for category in AUDIT_CATEGORIES:
        entries = grouped[category]
        if category.startswith("uncertain_") and all_uncertain:
            samples[category] = entries
        else:
            samples[category] = entries[:sample_size]
    return {
        "status": payload.get("status", "REVIEW_REQUIRED"),
        "dataset_fingerprint": payload["dataset_fingerprint"],
        "cache_status": payload.get("cache_status"),
        "cache_source_id": payload.get("cache_source_id"),
        "recomputed_from_cache": bool(payload.get("recomputed_from_cache")),
        "candidate_count": payload["candidate_count"],
        "counts": payload["counts"],
        "verification": payload["verification"],
        "samples": samples,
        "stored_records_by_category": audit_category_counts(payload),
        "included_records_by_category": {key: len(rows) for key, rows in samples.items()},
        "all_uncertain_included": bool(all_uncertain),
        "source_samples_exhaustive": bool(payload.get("uncertain_pairs_complete")) if all_uncertain else False,
        "uncertain_pairs_complete": bool(payload.get("uncertain_pairs_complete")) or
                                    bool(payload.get("all_uncertain_included") and
                                         payload.get("source_samples_exhaustive")),
        "release_note": "Audit sampling/recomputation does not approve or change contract release_status.",
    }


def audit_category_counts(payload):
    """Return available record counts by category without implying completeness."""
    grouped = _pairs_by_category(payload)
    return {key: len(grouped[key]) for key in AUDIT_CATEGORIES}


def recompute_from_cache(dataset_root, cache_path, cache_source_id, *, verify_cache_hashes=False,
                         expected_fingerprint=None, logger=print):
    """Re-run candidate verification from a compatible cache without image decode/hash."""
    from src.data.eda_scan import fast_inventory, deep_scan

    inventory = fast_inventory(dataset_root, logger=logger)
    if inventory["status"] != "ok":
        raise ValueError(f"DATASET_INVENTORY_INVALID: {dataset_root}")
    result = deep_scan(inventory, logger=logger, cache_path=cache_path, reuse_cache=True,
                       verify_cache_hashes=verify_cache_hashes, cache_source_id=cache_source_id,
                       require_cache_hit=True, collect_all_uncertain=True)
    if result["cache_status"] != "hit":
        raise RuntimeError("COMPATIBLE_DEEP_CACHE_REQUIRED: refusing image decode/hash fallback")
    if expected_fingerprint and result["dataset_fingerprint"] != expected_fingerprint:
        raise ValueError("DATASET_FINGERPRINT_MISMATCH: cache belongs to a different image inventory")
    root = Path(dataset_root).resolve()

    def portable_pairs(pairs):
        result_pairs = []
        for pair in pairs:
            converted = dict(pair)
            for key in ("path_a", "path_b"):
                converted[key] = Path(pair[key]).resolve().relative_to(root).as_posix()
            result_pairs.append(converted)
        return result_pairs

    all_uncertain = result["near_uncertain_pairs_all"]
    if all_uncertain is None:
        raise RuntimeError("UNCERTAIN_PAIR_RECOMPUTE_FAILED: verifier did not return all uncertain pairs")
    return {
        "status": "REVIEW_REQUIRED",
        "dataset_fingerprint": result["dataset_fingerprint"],
        "candidate_count": result["near_duplicate_candidate_count"],
        "counts": result["near_verification_counts"],
        "verification": result["near_verification"],
        "verified_pair_count": len(result["near_duplicate_pairs"]),
        "verified_pair_sample": portable_pairs(result["near_duplicate_pairs"][:500]),
        "uncertain_same_label_pair_sample": portable_pairs(
            result["near_uncertain_pair_samples_by_label"]["same_label"]),
        "uncertain_cross_label_pair_sample": portable_pairs(
            result["near_uncertain_pair_samples_by_label"]["cross_label"]),
        "uncertain_pair_sample": portable_pairs(result["near_uncertain_pair_samples"]),
        "uncertain_pairs": portable_pairs(all_uncertain),
        "uncertain_pairs_complete": True,
        "rejected_pair_sample": portable_pairs(result["near_rejected_pair_samples"]),
        "samples_are_not_exhaustive": False,
        "recomputed_from_cache": True,
        "cache_status": result["cache_status"],
        "cache_source_id": cache_source_id,
        "strict_cache_sha256_verified": bool(verify_cache_hashes),
        "release_note": "Complete uncertain-pair recomputation is evidence only; contract remains REVIEW_REQUIRED.",
    }


def write_contact_sheets(sample, dataset_root, output_path, *, page_size=24,
                         categories=None):
    if page_size < 1:
        raise ValueError("page_size must be positive")
    root = Path(dataset_root).resolve()
    groups = sample["samples"]
    categories = categories or [key for key in AUDIT_CATEGORIES if groups.get(key)]
    pairs = [(category, pair) for category in categories for pair in groups.get(category, [])]
    if not pairs:
        raise ValueError("No sampled image pairs are available for contact sheets")
    base = Path(output_path)
    base.parent.mkdir(parents=True, exist_ok=True)
    cell_w, image_h, text_h = 420, 300, 76
    row_h = image_h + text_h
    outputs = []
    for page_start in range(0, len(pairs), page_size):
        page_pairs = pairs[page_start:page_start + page_size]
        sheet = Image.new("RGB", (cell_w * 2, row_h * len(page_pairs)), "white")
        draw = ImageDraw.Draw(sheet)
        for row_index, (category, pair) in enumerate(page_pairs):
            y = row_index * row_h
            for col, key in enumerate(("path_a", "path_b")):
                relative = Path(pair[key])
                target = (root / relative).resolve()
                try:
                    target.relative_to(root)
                except ValueError as exc:
                    raise ValueError(f"Sample path escapes dataset root: {pair[key]}") from exc
                with Image.open(target) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                    image.thumbnail((cell_w - 8, image_h))
                    x = col * cell_w + (cell_w - image.width) // 2
                    sheet.paste(image, (x, y))
                label = pair.get("label_a" if col == 0 else "label_b", "<unknown>")
                draw.text((col * cell_w + 4, y + image_h + 1),
                          f"{label} | {pair[key]}", fill="black")
            draw.text((4, y + image_h + 20),
                      f"{category} [{pair.get('status', category)}] | aHash d={pair.get('distance')} | SSIM={pair.get('ssim')} | "
                      f"gray MAE={pair.get('mae_gray_0_255')} | RGB MAE={pair.get('mae_rgb_0_255')}",
                      fill="navy")
        page_index = page_start // page_size + 1
        page_path = base.with_name(f"{base.stem}_page_{page_index:03d}{base.suffix or '.png'}")
        sheet.save(page_path)
        outputs.append(page_path)
    return outputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="Existing near_duplicate_audit.json")
    parser.add_argument("--recompute-from-cache", action="store_true",
                        help="Re-run the pair verifier from a compatible Sprint 08C deep cache; never falls back to image decoding")
    parser.add_argument("--dataset-root", help="Mounted PlantVillage color root")
    parser.add_argument("--cache", help="Compatible Sprint 08C deep scan cache JSON")
    parser.add_argument("--cache-source-id", help="Exact owner/dataset@version used to create the cache")
    parser.add_argument("--verify-cache-hashes", action="store_true",
                        help="Re-read all image bytes for SHA validation while reusing cached descriptors")
    parser.add_argument("--expected-fingerprint", help="Refuse recompute if dataset fingerprint differs from prior audit")
    parser.add_argument("--output", required=True, help="JSON audit/review bundle output")
    parser.add_argument("--sample-size", type=int, default=50,
                        help="Maximum verified/rejected sample count per category")
    parser.add_argument("--all-uncertain", action="store_true",
                        help="Include every uncertain pair; requires exhaustive audit or --recompute-from-cache")
    parser.add_argument("--contact-sheet", help="PNG path prefix; paginated contact sheets are written")
    parser.add_argument("--page-size", type=int, default=12, help="Image pairs per contact sheet page")
    parser.add_argument("--category", choices=AUDIT_CATEGORIES, action="append",
                        help="Only render selected category (repeatable); defaults to all available categories")
    args = parser.parse_args(argv)
    if args.recompute_from_cache:
        if not all((args.dataset_root, args.cache)):
            parser.error("--recompute-from-cache requires --dataset-root and --cache")
        expected_fingerprint = args.expected_fingerprint
        if args.input:
            prior = load_audit(args.input)
            expected_fingerprint = expected_fingerprint or prior["dataset_fingerprint"]
        payload = recompute_from_cache(args.dataset_root, args.cache, args.cache_source_id,
                                       verify_cache_hashes=args.verify_cache_hashes,
                                       expected_fingerprint=expected_fingerprint)
    else:
        if not args.input:
            parser.error("--input is required unless --recompute-from-cache is selected")
        payload = load_audit(args.input)
    sample = sample_audit(payload, args.sample_size, all_uncertain=args.all_uncertain)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(sample, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Audit bundle written: {output}")
    if args.contact_sheet:
        if not args.dataset_root:
            parser.error("--contact-sheet requires --dataset-root")
        paths = write_contact_sheets(sample, args.dataset_root, args.contact_sheet,
                                     page_size=args.page_size, categories=args.category)
        print(f"Contact sheet pages: {len(paths)}; first={paths[0]}; last={paths[-1]}")
    print(json.dumps({"candidate_count": sample["candidate_count"], "counts": sample["counts"],
                      "review_samples": {key: len(rows) for key, rows in sample["samples"].items()},
                      "stored_records_by_category": sample["stored_records_by_category"],
                      "uncertain_pairs_complete": sample["source_samples_exhaustive"],
                      "status": sample["status"], "dataset_fingerprint": sample["dataset_fingerprint"]},
                     indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
