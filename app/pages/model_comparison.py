"""Model Comparison page (So sánh mô hình) for Plant Disease Detection AI.

Rigorously benchmarks performance between CNN Baseline and MobileNetV2:
- Reads evaluation metrics from artifacts/metrics/ and artifacts/runs/
- Displays Accuracy, Loss, Precision, Recall, and F1-score when data exists
- Strictly displays NOT_RUN when experimental data is not yet available
- Clearly distinguishes preliminary validation metrics from official test evaluation
- Renders confusion matrices and loss/accuracy curves from artifacts/figures/
- Strictly avoids generating synthetic metrics or fake benchmark numbers
"""

from typing import Any, Dict, List, Optional
import streamlit as st

from app.components.cards import render_callout, render_empty_state, render_metric_card
from app.config import FIGURES_DIR, METRICS_DIR
from app.services.artifact_loader import (
    get_comparison_summary,
    get_model_evaluation_record,
    get_model_metrics,
    get_preliminary_comparison_csv,
    list_evaluation_figures,
)


def _fmt_metric(val: Any, is_pct: bool = False, decimals: int = 4) -> str:
    """Format numeric metrics or display NOT_RUN when data has not been measured."""
    if val is None or val in ["NOT_RUN", "N/A", ""]:
        return "NOT_RUN"
    if isinstance(val, (int, float)):
        if is_pct:
            return f"{val * 100:.2f}%"
        return f"{val:.{decimals}f}" if isinstance(val, float) else str(val)
    return str(val)


def render() -> None:
    """Render the Model Comparison page."""
    st.markdown("## ⚖️ Đối Sánh Hiệu Năng Mô Hình")
    st.markdown(
        "So sánh chuyên sâu giữa **CNN Baseline (3-Block Custom)** và "
        "**MobileNetV2 (Transfer Learning)** dựa trên các thang đo khoa học chuẩn mực: "
        "**Accuracy, Loss, Precision, Recall, F1-Score**, thời gian suy luận và dung lượng checkpoint."
    )

    # 1. Fetch real evaluation records safely
    cnn_rec = get_model_evaluation_record("cnn")
    mob_rec = get_model_evaluation_record("mobilenetv2")
    figures = list_evaluation_figures()

    # Determine overall evaluation status
    has_test_data = (
        cnn_rec.get("status") == "COMPLETED"
        or mob_rec.get("status") == "COMPLETED"
        or cnn_rec.get("evaluation_scope") == "official_test"
        or mob_rec.get("evaluation_scope") == "official_test"
    )
    has_preliminary_data = (
        cnn_rec.get("status") == "MEASURED_VALIDATION_ONLY"
        or mob_rec.get("status") == "MEASURED_VALIDATION_ONLY"
        or cnn_rec.get("is_preliminary") is True
        or mob_rec.get("is_preliminary") is True
    )

    # 2. Status Callout with explicit scientific hierarchy
    if has_test_data:
        render_callout(
            "✅ Trạng Thái: Đã Kiểm Định Tập Test Chính Thức",
            "Các số liệu thực nghiệm dưới đây được trích xuất từ quá trình đánh giá độc lập trên tập Test chuẩn mực "
            "(không tham gia vào quá trình lan truyền ngược hoặc chọn lọc checkpoint).",
            level="success",
            icon="🏆",
        )
    elif has_preliminary_data:
        render_callout(
            "⚠️ Trạng Thái: Đánh Giá Sơ Bộ (Preliminary Validation Only)",
            "Số liệu dưới đây được trích xuất từ tập Validation (dùng để chọn checkpoint `best_model.keras`). "
            "Đây là kết quả hỗ trợ chẩn đoán bước đầu và **CHƯA PHẢI là kết quả kiểm định không thiên vị trên tập Test chính thức**. "
            "Mô hình vẫn đang ở trạng thái `REVIEW_REQUIRED`.",
            level="warning",
            icon="🔬",
        )
    else:
        render_callout(
            "🔬 Trạng Thái Thực Nghiệm: Chưa có kết quả huấn luyện (NOT_RUN)",
            "Hệ thống hiện ghi nhận trạng thái **NOT_RUN** từ tệp đối sánh `artifacts/metrics/preliminary_model_comparison.csv`. "
            "Cả hai mô hình CNN Baseline và MobileNetV2 đang chờ huấn luyện trên môi trường GPU Kaggle/Colab. "
            "Theo nguyên tắc liêm chính khoa học, hệ thống **tuyệt đối từ chối tạo số liệu giả**, "
            "hiển thị chính xác **NOT_RUN** cho tất cả các chỉ số.",
            level="warning",
            icon="⏳",
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # 3. Core Metrics Dashboard (Side-by-side Overview)
    st.markdown("### 📊 Tổng Hợp 5 Chỉ Số Khoa Học Trọng Yếu")

    col_cnn_card, col_mob_card = st.columns(2, gap="large")

    with col_cnn_card:
        st.markdown("#### 🧱 CNN Baseline (Custom 3-Block)")
        cnn_status = cnn_rec.get("status", "NOT_RUN")
        status_badge_cnn = "Đã kiểm định" if cnn_status == "COMPLETED" else ("Validation Sơ Bộ" if "VALIDATION" in str(cnn_status) else "NOT_RUN")
        badge_type_cnn = "ready" if cnn_status == "COMPLETED" else ("warning" if "VALIDATION" in str(cnn_status) else "pending")

        c1, c2 = st.columns(2)
        with c1:
            render_metric_card("Accuracy", _fmt_metric(cnn_rec.get("accuracy"), is_pct=True), "Độ chính xác phân loại", badge=status_badge_cnn, badge_type=badge_type_cnn)
            render_metric_card("Macro Precision", _fmt_metric(cnn_rec.get("precision"), is_pct=True), "Độ chuẩn xác giữa các lớp", badge="Precision", badge_type="info")
        with c2:
            render_metric_card("Loss", _fmt_metric(cnn_rec.get("test_loss")), "Hàm mất mát phân loại", badge="Loss", badge_type="info")
            render_metric_card("Macro Recall", _fmt_metric(cnn_rec.get("recall"), is_pct=True), "Độ nhạy phát hiện bệnh", badge="Recall", badge_type="info")

        render_metric_card("Macro F1-Score", _fmt_metric(cnn_rec.get("f1_score"), is_pct=True), "Trung bình điều hòa Precision & Recall", badge="F1-Score", badge_type=badge_type_cnn)

    with col_mob_card:
        st.markdown("#### ⚡ MobileNetV2 (Transfer Learning)")
        mob_status = mob_rec.get("status", "NOT_RUN")
        status_badge_mob = "Đã kiểm định" if mob_status == "COMPLETED" else ("Validation Sơ Bộ" if "VALIDATION" in str(mob_status) else "NOT_RUN")
        badge_type_mob = "ready" if mob_status == "COMPLETED" else ("warning" if "VALIDATION" in str(mob_status) else "pending")

        m1, m2 = st.columns(2)
        with m1:
            render_metric_card("Accuracy", _fmt_metric(mob_rec.get("accuracy"), is_pct=True), "Độ chính xác phân loại", badge=status_badge_mob, badge_type=badge_type_mob)
            render_metric_card("Macro Precision", _fmt_metric(mob_rec.get("precision"), is_pct=True), "Độ chuẩn xác giữa các lớp", badge="Precision", badge_type="info")
        with m2:
            render_metric_card("Loss", _fmt_metric(mob_rec.get("test_loss")), "Hàm mất mát phân loại", badge="Loss", badge_type="info")
            render_metric_card("Macro Recall", _fmt_metric(mob_rec.get("recall"), is_pct=True), "Độ nhạy phát hiện bệnh", badge="Recall", badge_type="info")

        render_metric_card("Macro F1-Score", _fmt_metric(mob_rec.get("f1_score"), is_pct=True), "Trung bình điều hòa Precision & Recall", badge="F1-Score", badge_type=badge_type_mob)

    st.markdown("<br>", unsafe_allow_html=True)

    # 4. Detailed Comparative Table
    st.markdown("### 📋 Bảng Đối Sánh Chi Tiết Toàn Diện")
    st.caption("Dữ liệu được cập nhật tự động từ artifacts huấn luyện (`artifacts/metrics/` và `artifacts/runs/`):")

    # Scope descriptor
    def _scope_text(rec: Dict[str, Any]) -> str:
        s = rec.get("status", "NOT_RUN")
        if s == "COMPLETED":
            return "Test Set chính thức"
        elif "VALIDATION" in str(s):
            return "Validation sơ bộ (Selection set)"
        return "NOT_RUN (Chưa có dữ liệu)"

    cnn_acc_str = _fmt_metric(cnn_rec.get("accuracy"), is_pct=True)
    mob_acc_str = _fmt_metric(mob_rec.get("accuracy"), is_pct=True)
    cnn_loss_str = _fmt_metric(cnn_rec.get("test_loss"))
    mob_loss_str = _fmt_metric(mob_rec.get("test_loss"))
    cnn_prec_str = _fmt_metric(cnn_rec.get("precision"), is_pct=True)
    mob_prec_str = _fmt_metric(mob_rec.get("precision"), is_pct=True)
    cnn_rec_str = _fmt_metric(cnn_rec.get("recall"), is_pct=True)
    mob_rec_str = _fmt_metric(mob_rec.get("recall"), is_pct=True)
    cnn_f1_str = _fmt_metric(cnn_rec.get("f1_score"), is_pct=True)
    mob_f1_str = _fmt_metric(mob_rec.get("f1_score"), is_pct=True)

    cnn_lat = cnn_rec.get("latency_ms")
    mob_lat = mob_rec.get("latency_ms")
    cnn_lat_str = f"{cnn_lat:.1f} ms" if isinstance(cnn_lat, (int, float)) else "NOT_RUN"
    mob_lat_str = f"{mob_lat:.1f} ms" if isinstance(mob_lat, (int, float)) else "NOT_RUN"

    cnn_size = cnn_rec.get("model_size_mb")
    mob_size = mob_rec.get("model_size_mb")
    cnn_size_str = f"{cnn_size:.2f} MB" if isinstance(cnn_size, (int, float)) else "NOT_RUN"
    mob_size_str = f"{mob_size:.2f} MB" if isinstance(mob_size, (int, float)) else "NOT_RUN"

    comp_table_md = f"""
| Tiêu chí đối sánh | CNN Baseline (Custom 3-Block) | MobileNetV2 (Transfer Learning) | Phạm vi đánh giá | Đơn vị / Ý nghĩa |
| :--- | :---: | :---: | :---: | :--- |
| **Trạng thái thực nghiệm** | `{cnn_rec.get('status', 'NOT_RUN')}` | `{mob_rec.get('status', 'NOT_RUN')}` | `{_scope_text(cnn_rec)}` | Trạng thái pipeline |
| **Accuracy** | **{cnn_acc_str}** | **{mob_acc_str}** | Tập đánh giá | Tỉ lệ dự đoán đúng toàn bộ |
| **Loss** | **{cnn_loss_str}** | **{mob_loss_str}** | Tập đánh giá | Giá trị hàm mất mát phân loại |
| **Macro Precision** | **{cnn_prec_str}** | **{mob_prec_str}** | Tập đánh giá | Độ chính xác trung bình giữa 38 lớp |
| **Macro Recall** | **{cnn_rec_str}** | **{mob_rec_str}** | Tập đánh giá | Độ nhạy phát hiện bệnh giữa 38 lớp |
| **Macro F1-Score** | **{cnn_f1_str}** | **{mob_f1_str}** | Tập đánh giá | Trung bình điều hòa Precision & Recall |
| **Độ trễ suy luận (Latency)** | `{cnn_lat_str}` | `{mob_lat_str}` | CPU / GPU Inference | Thời gian xử lý trung bình mỗi ảnh |
| **Dung lượng Checkpoint** | `{cnn_size_str}` | `{mob_size_str}` | Kích thước file `.keras` | Dung lượng bộ nhớ lưu trữ mô hình |
| **Chiến lược tiền xử lý** | Rescaling `[0, 1]` | Rescaling `[-1, 1]` | Chuẩn hóa ảnh đầu vào | Yêu cầu chuẩn hóa tensor ảnh |
| **Kiến trúc mạng** | 3 khối Conv2D + BN + GAP | Inverted Residuals & Bottlenecks | Cấu trúc nơ-ron | Cơ chế trích xuất đặc trưng |
| **Chiến lược huấn luyện** | Scratch (Adam, lr=1e-3) | ImageNet Transfer Learning | Bộ tối ưu hóa & Weights | Khởi tạo trọng số |
"""
    st.markdown(comp_table_md)

    # Footnote on scientific evaluation methodology
    st.markdown(
        """
        <div style="font-size: 0.85rem; color: #546E7A; background-color: #F8F9FA; padding: 0.75rem 1rem; border-radius: 6px; border-left: 4px solid #78909C; margin-top: 0.5rem;">
            📌 <strong>Quy chuẩn đánh giá khoa học:</strong><br>
            • <code>NOT_RUN</code>: Chưa có artifact hoàn thành từ GPU Kaggle/Colab trong workspace.<br>
            • <strong>Validation sơ bộ (Preliminary Validation):</strong> Đo trên tập Validation nhằm chọn checkpoint tối ưu (<code>best_model.keras</code>). Do validation được dùng để chọn model nên chưa phải là ước lượng không thiên vị.<br>
            • <strong>Kiểm định Test (Official Test Evaluation):</strong> Đo độc lập trên tập Test chưa từng được dùng trong huấn luyện để đánh giá độ chính xác tổng quát hóa thực tế.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # 5. Visual Figures Section (Confusion Matrix & Training Curves)
    st.markdown("### 🖼️ Biểu Đồ Thực Nghiệm & Ma Trận Nhầm Lẫn")

    confusion_matrices = [f for f in figures if f["category"] == "confusion_matrix"]
    training_curves = [f for f in figures if f["category"] == "training_curves"]

    col_fig1, col_fig2 = st.columns(2, gap="large")

    with col_fig1:
        if training_curves:
            st.markdown("#### 📉 Đường Cong Huấn Luyện (Loss & Accuracy)")
            for f in training_curves:
                scope = f.get("evaluation_scope", "UNVERIFIED_SCOPE")
                if scope == "OFFICIAL_TEST":
                    scope_tag = "✅ Huấn Luyện & Test Chính Thức"
                elif scope in ["PRELIMINARY_VALIDATION_ONLY", "preliminary_validation"]:
                    scope_tag = "⚠️ Validation Sơ Bộ"
                else:
                    scope_tag = "❓ Chưa xác minh phạm vi"
                src_tag = f" [Nguồn: {f['source_run']}]" if f.get("source_run") else ""
                caption_text = f"{f.get('title', f['name'])}{src_tag} — {scope_tag}"
                st.image(f["path"], caption=caption_text, use_container_width=True)
        else:
            render_empty_state(
                "Đường cong Huấn luyện (Loss & Accuracy)",
                "Biểu đồ biểu diễn quá trình hội tụ qua từng Epoch huấn luyện.",
                icon="📉",
                hint=f"{FIGURES_DIR / 'training_curves_*.png'}",
            )

    with col_fig2:
        if confusion_matrices:
            st.markdown("#### 🎯 Ma Trận Nhầm Lẫn (Confusion Matrix)")
            for f in confusion_matrices:
                scope = f.get("evaluation_scope", "UNVERIFIED_SCOPE")
                if scope == "OFFICIAL_TEST":
                    scope_tag = "✅ Test Chính Thức"
                elif scope in ["PRELIMINARY_VALIDATION_ONLY", "preliminary_validation"]:
                    scope_badge = "⚠️ Validation Sơ Bộ (Chưa phải Test)"
                    scope_tag = "⚠️ Validation Sơ Bộ"
                else:
                    scope_tag = "❓ Chưa xác minh phạm vi (Unverified)"
                src_tag = f" [Nguồn: {f['source_run']}]" if f.get("source_run") else ""
                caption_text = f"{f.get('title', f['name'])}{src_tag} — {scope_tag}"
                st.image(f["path"], caption=caption_text, use_container_width=True)
        else:
            render_empty_state(
                "Ma trận nhầm lẫn (Confusion Matrix)",
                "Ma trận đánh giá độ nhầm lẫn giữa 38 lớp bệnh cây trồng trên tập kiểm thử.",
                icon="🎯",
                hint=f"{FIGURES_DIR / 'confusion_matrix_*.png'}",
            )
