"""Human-in-the-loop review for uncertain PlantVillage image pairs."""
from __future__ import annotations

import os
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from app.services.dataset_review import (
    DECISIONS,
    REVIEW_DB_PATH,
    RISK_LABELS,
    ReviewDataError,
    ReviewStore,
    load_review_dataset,
    resolve_review_image,
)


@st.cache_data(show_spinner="Đang xác minh manifest và toàn bộ audit uncertain…")
def _load_review_dataset() -> dict[str, Any]:
    return load_review_dataset()


@st.cache_resource
def _get_review_store(db_path: str) -> ReviewStore:
    return ReviewStore(Path(db_path))


def _review_db_path() -> Path:
    override = os.environ.get("PLANT_DISEASE_REVIEW_DB")
    return Path(override).expanduser().resolve() if override else REVIEW_DB_PATH


def _priority(pair: dict[str, Any]) -> tuple[Any, ...]:
    # Contract guidance: inspect every cross-label candidate before the remaining strata.
    if pair["cross_label"]:
        risk_order = 0 if pair["cross_split"] else 1
    elif pair["cross_split"]:
        risk_order = 2
    elif pair["quarantined_endpoint"]:
        risk_order = 3
    else:
        risk_order = 4
    return (
        risk_order,
        -pair["similarity_thresholds_met"],
        -pair["ssim"],
        pair["mae_gray_0_255"],
        pair["mae_rgb_0_255"],
        pair["distance"],
        pair["pair_id"],
    )


def _split_label(value: str) -> str:
    return {
        "train": "Train",
        "validation": "Validation",
        "test": "Test (đang khóa)",
        "quarantined": "Đã quarantine · chưa gán split",
        "unknown": "Chưa xác định split",
    }.get(value, value)


def _risk_summary(pairs: list[dict[str, Any]], decisions: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for risk in ("critical", "high_split", "high_label", "quarantined", "standard"):
        group = [pair for pair in pairs if pair["risk_tier"] == risk]
        held = sum(pair["touches_test"] for pair in group)
        reviewable = [pair for pair in group if pair["reviewable"]]
        finalized = sum(
            decisions.get(pair["pair_id"], {}).get("decision") in {"duplicate", "not_duplicate"}
            for pair in reviewable
        )
        rows.append({
            "Mức ưu tiên": RISK_LABELS[risk],
            "Tổng cặp": len(group),
            "Có thể mở ảnh": len(reviewable),
            "Đang khóa vì test": held,
            "Đã kết luận": finalized,
            "Cần quyết định": len(group) - finalized,
        })
    return pd.DataFrame(rows)


def _similarity_summary(pairs: list[dict[str, Any]]) -> pd.DataFrame:
    counts = Counter(pair["similarity_band"] for pair in pairs)
    return pd.DataFrame([
        {"Khoảng cách với ngưỡng verified": label, "Số cặp": count}
        for label, count in counts.most_common()
    ])


def _filtered_pairs(
    pairs: list[dict[str, Any]],
    current: dict[str, dict[str, Any]],
    risk_filter: str,
    review_filter: str,
    class_query: str,
) -> list[dict[str, Any]]:
    result = []
    query = class_query.strip().casefold()
    for pair in pairs:
        if not pair["reviewable"]:
            continue
        if risk_filter != "Tất cả" and pair["risk_tier"] != risk_filter:
            continue
        decision = current.get(pair["pair_id"], {}).get("decision")
        is_reviewed = decision is not None
        is_finalized = decision in {"duplicate", "not_duplicate"}
        if review_filter == "Cần quyết định" and is_finalized:
            continue
        if review_filter == "Chưa review" and is_reviewed:
            continue
        if review_filter == "Đã kết luận" and not is_finalized:
            continue
        if query and query not in pair["label_a"].casefold() and query not in pair["label_b"].casefold():
            continue
        result.append(pair)
    return sorted(result, key=_priority)


def render() -> None:
    st.title("Review cặp ảnh near-duplicate")
    st.caption(
        "Review hỗ trợ quyết định của con người. Chấm điểm tương đồng không tự kết luận trùng ảnh, "
        "không sửa nhãn/split và không thay đổi trạng thái phát hành dataset."
    )

    try:
        data = _load_review_dataset()
        store = _get_review_store(str(_review_db_path()))
    except (ReviewDataError, OSError, ValueError) as exc:
        st.error(f"Không thể mở bộ review: {exc}", title="Dữ liệu review chưa sẵn sàng")
        return

    history_ok, bad_event = store.verify_history()
    if not history_ok:
        st.error(
            f"Chuỗi lịch sử review không hợp lệ tại sự kiện {bad_event}. Đã khóa ghi quyết định mới.",
            title="Cần kiểm tra tính toàn vẹn lịch sử",
        )

    pairs = data["pairs"]
    reviewable_pairs = data["reviewable_pairs"]
    current = store.current_decisions()
    counts = data["audit"]["counts"]
    held_test = sum(pair["touches_test"] for pair in pairs)
    cross_split = sum(pair["cross_split"] for pair in pairs)
    cross_label = sum(pair["cross_label"] for pair in pairs)

    metrics = st.columns(4)
    metrics[0].metric("Cặp uncertain", f"{len(pairs):,}")
    metrics[1].metric("Khác nhãn", f"{cross_label:,}")
    metrics[2].metric("Khác split", f"{cross_split:,}")
    metrics[3].metric("Có thể mở ảnh", f"{len(reviewable_pairs):,}")

    st.warning(
        f"Đang khóa nội dung của {held_test:,} cặp có ít nhất một ảnh thuộc test split: "
        "không hiển thị ảnh, đường dẫn, tên lớp hay metric theo từng cặp. "
        "Tập test chưa được mở để đánh giá mô hình.",
        title="Bảo vệ test split",
    )
    if not history_ok:
        st.info("Có thể xem các quyết định đã lưu, nhưng chưa thể ghi thêm quyết định cho đến khi lịch sử được kiểm tra.")

    reviewed = sum(pair["pair_id"] in current for pair in reviewable_pairs)
    finalized = sum(
        current.get(pair["pair_id"], {}).get("decision") in {"duplicate", "not_duplicate"}
        for pair in reviewable_pairs
    )
    needs_followup = sum(
        current.get(pair["pair_id"], {}).get("decision") not in {"duplicate", "not_duplicate"}
        for pair in pairs
    )
    progress = reviewed / len(reviewable_pairs) if reviewable_pairs else 0.0
    st.progress(progress, text=f"Đã có đánh giá ban đầu {reviewed:,} / {len(reviewable_pairs):,} cặp mở được")
    st.caption(f"Đã kết luận: {finalized:,} · Còn cần quyết định/review tiếp: {needs_followup:,} (gồm cặp test đang khóa).")
    st.caption(
        f"Contract: `{data['contract']['release_status']}` · "
        f"audit SHA-256: `{data['audit_sha256']}` · "
        f"fingerprint nguồn: `{data['source_fingerprint']}`"
    )

    st.subheader("Tổng hợp mức ưu tiên")
    st.dataframe(_risk_summary(pairs, current), hide_index=True, width="stretch", alt="Số cặp theo mức rủi ro và trạng thái review")
    st.caption(
        f"Audit đầy đủ: {counts.get('uncertain_same_label', 0):,} cặp cùng nhãn, "
        f"{counts.get('uncertain_cross_label', 0):,} cặp khác nhãn; "
        f"{data['cross_split_counts'].get('train ↔ validation', 0):,} cặp train–validation khác split."
    )

    similarity_col, rules_col = st.columns((1.1, 1))
    with similarity_col:
        st.subheader("Mức tương đồng")
        st.dataframe(_similarity_summary(pairs), hide_index=True, width="stretch", alt="Số cặp theo số ngưỡng verified đạt được")
    with rules_col:
        verified = data["verification"]["verified_rule"]
        uncertain = data["verification"]["uncertain_rule"]
        st.subheader("Ngưỡng của audit")
        st.caption(
            f"Uncertain: SSIM ≥ {uncertain['ssim_min']}, MAE xám ≤ {uncertain['grayscale_mae_max']}, "
            f"MAE RGB ≤ {uncertain['rgb_thumbnail_mae_max']}. "
            f"Verified cần đồng thời SSIM ≥ {verified['ssim_min']}, "
            f"MAE xám ≤ {verified['grayscale_mae_max']} và MAE RGB ≤ {verified['rgb_thumbnail_mae_max']}."
        )

    st.divider()
    st.subheader("Hàng đợi review")
    filter_cols = st.columns((1, 1, 1.4))
    risk_labels = {
        "Tất cả": "Tất cả mức ưu tiên",
        "critical": RISK_LABELS["critical"],
        "high_split": RISK_LABELS["high_split"],
        "high_label": RISK_LABELS["high_label"],
        "quarantined": RISK_LABELS["quarantined"],
        "standard": RISK_LABELS["standard"],
    }
    risk_choice = filter_cols[0].selectbox("Mức ưu tiên", list(risk_labels), format_func=lambda key: risk_labels[key], key="review_risk_filter")
    state_choice = filter_cols[1].selectbox(
        "Trạng thái", ["Cần quyết định", "Chưa review", "Đã kết luận", "Tất cả"],
        key="review_status_filter",
    )
    class_query = filter_cols[2].text_input("Tìm theo tên lớp", key="review_class_query", placeholder="Ví dụ: Tomato, Apple…")

    visible = _filtered_pairs(reviewable_pairs, current, risk_choice, state_choice, class_query)
    if not visible:
        st.info("Không có cặp phù hợp bộ lọc hiện tại.")
        return

    option_labels = {
        pair["pair_id"]: (
            f"{RISK_LABELS[pair['risk_tier']]} · {pair['split_a']} ↔ {pair['split_b']} · "
            f"SSIM {pair['ssim']:.4f} · d={pair['distance']} · {pair['pair_id'][:8]}"
        )
        for pair in visible
    }
    selected_id = st.selectbox(
        "Chọn cặp ảnh",
        options=list(option_labels),
        format_func=lambda pair_id: option_labels[pair_id],
        key="review_pair_selector",
    )
    pair = next(item for item in visible if item["pair_id"] == selected_id)

    reason_parts = []
    if pair["cross_split"]:
        reason_parts.append("Hai ảnh nằm ở các split khác nhau, cần xem xét nguy cơ leakage.")
    if pair["cross_label"]:
        reason_parts.append("Hai ảnh mang nhãn lớp khác nhau, cần kiểm tra khả năng gán nhãn sai.")
    if pair["quarantined_endpoint"]:
        reason_parts.append("Có endpoint đã quarantine và không có split trong manifest.")
    if not reason_parts:
        reason_parts.append("Cùng nhãn và cùng split; audit đánh dấu vùng tương đồng trung gian để người review phân định.")

    st.markdown(f"### {RISK_LABELS[pair['risk_tier']]}")
    st.info(" ".join(reason_parts), title="Lý do được đưa vào hàng đợi")

    left, right = st.columns(2, gap="large")
    endpoints = (("A", pair["path_a"], pair["label_a"], pair["split_a"]),
                 ("B", pair["path_b"], pair["label_b"], pair["split_b"]))
    for column, (letter, relative_path, label, split) in zip((left, right), endpoints):
        with column:
            st.markdown(f"#### Ảnh {letter}")
            st.markdown(f"**Lớp:** `{label}`  \n**Split:** {_split_label(split)}")
            try:
                image_path = resolve_review_image(relative_path, dataset_root=data["dataset_root"])
                st.image(
                    str(image_path),
                    width="stretch",
                    alt=f"Ảnh {letter}, lớp {label}, trạng thái split {_split_label(split)}",
                )
            except (ReviewDataError, OSError) as exc:
                st.error(f"Không tải được ảnh {letter}: {exc}")
            st.caption(f"Đường dẫn tương đối: `{relative_path}`")

    sim_cols = st.columns(4)
    sim_cols[0].metric("SSIM", f"{pair['ssim']:.6f}")
    sim_cols[1].metric("MAE ảnh xám", f"{pair['mae_gray_0_255']:.4f} / 255")
    sim_cols[2].metric("MAE RGB", f"{pair['mae_rgb_0_255']:.4f} / 255")
    sim_cols[3].metric("Khoảng cách aHash", str(pair["distance"]))
    st.caption(f"Phân loại tương đồng: **{pair['similarity_band']}**.")
    st.warning(
        "Đây là điểm so khớp thumbnail sau các phép xoay/lật; điểm tương đồng không chứng minh cùng một chiếc lá "
        "và không tự tạo quyết định loại bỏ, đổi nhãn hay đổi split."
    )

    previous = current.get(pair["pair_id"])
    decision_codes = list(DECISIONS)
    default_index = decision_codes.index(previous["decision"]) if previous and previous["decision"] in decision_codes else None
    with st.form(f"review_form_{pair['pair_id']}"):
        reviewer = st.text_input(
            "Tên người review",
            value=previous["reviewer"] if previous else st.session_state.get("dataset_reviewer_name", ""),
            max_chars=120,
            key=f"reviewer_{pair['pair_id']}",
        )
        chosen_decision = st.radio(
            "Kết luận review",
            options=decision_codes,
            index=default_index,
            format_func=lambda key: DECISIONS[key],
            horizontal=False,
            key=f"decision_{pair['pair_id']}",
        )
        note = st.text_area(
            "Ghi chú / lý do",
            value=previous["note"] if previous else "",
            max_chars=2000,
            key=f"note_{pair['pair_id']}",
            help="Bắt buộc ghi rõ căn cứ khi nghi ngờ sai nhãn; mọi lần lưu đều được giữ trong lịch sử.",
        )
        submitted = st.form_submit_button(
            "Lưu quyết định vào artifact review",
            type="primary",
            width="stretch",
            disabled=not history_ok,
        )
    if submitted:
        try:
            if chosen_decision is None:
                st.error("Hãy chọn một kết luận trước khi lưu.")
                return
            event = store.save_decision(pair, chosen_decision, reviewer, note)
            st.session_state["dataset_reviewer_name"] = reviewer.strip()
            st.success(f"Đã lưu phiên bản {event['revision']} cho cặp `{pair['pair_id'][:12]}`. Lịch sử được giữ append-only.")
            st.rerun()
        except (OSError, ValueError, sqlite3.Error) as exc:
            st.error(f"Không lưu được quyết định: {exc}")

    with st.expander("Lịch sử của cặp đang chọn", expanded=bool(previous)):
        history = store.history(pair["pair_id"], limit=100)
        if history:
            frame = pd.DataFrame(history)
            st.dataframe(
                frame[["event_id", "revision", "created_utc", "reviewer", "decision", "note", "event_hash"]],
                hide_index=True,
                width="stretch",
                alt="Lịch sử append-only của cặp ảnh đang chọn",
            )
        else:
            st.caption("Cặp này chưa có quyết định review.")

    st.divider()
    st.subheader("Báo cáo review có thể tiếp tục sau khi đóng ứng dụng")
    summary_json = store.export_summary(pairs)
    history_jsonl = store.export_history_jsonl()
    export_cols = st.columns(3)
    export_cols[0].download_button(
        "Tải báo cáo tổng hợp JSON",
        data=summary_json,
        file_name="dataset_review_summary.json",
        mime="application/json",
        width="stretch",
    )
    export_cols[1].download_button(
        "Tải lịch sử quyết định JSONL",
        data=history_jsonl,
        file_name="dataset_review_history.jsonl",
        mime="application/x-ndjson",
        width="stretch",
    )
    export_cols[2].download_button(
        "Tải hàng đợi review CSV",
        data=store.export_reviewable_queue_csv(pairs),
        file_name="dataset_review_queue.csv",
        mime="text/csv",
        width="stretch",
    )
    history_count = len(store.history(limit=10_000_000))
    st.caption(
        f"Kho quyết định bền vững: `{_review_db_path()}` · {history_count:,} sự kiện lịch sử · "
        f"chuỗi hash {'hợp lệ' if history_ok else 'không hợp lệ'}. "
        "Các cặp có test endpoint vẫn chờ xử lý; báo cáo luôn giữ contract ở REVIEW_REQUIRED."
    )

