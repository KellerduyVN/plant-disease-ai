"""Interactive Altair Chart Components for Plant Disease AI Dashboard.

Provides high-fidelity interactive charts:
- Dual-axis training curves (Accuracy & Loss over Epochs)
- Confusion Matrix Heatmap with tooltips and cell values
- Crop distribution bar chart across the 14 PlantVillage plant species
"""

from typing import Dict, List, Optional
import altair as alt
import pandas as pd


def create_training_history_chart(
    model_name: str = "MobileNetV2",
    history_data: Optional[Dict[str, List[float]]] = None,
    is_real_run: bool = False,
) -> Optional[alt.Chart]:
    """Create an interactive training history line chart matching the target UI.

    Args:
        model_name: Name of model for title/context.
        history_data: Optional dictionary containing epochs, train_acc, val_acc, train_loss, val_loss.
        is_real_run: Whether data comes from a completed run artifact.

    Returns:
        Altair Chart object.
    """
    if not history_data or not history_data.get("epoch"):
        return None

    epochs = history_data["epoch"]
    train_acc = history_data.get("train_acc", [])
    val_acc = history_data.get("val_acc", [])
    train_loss = history_data.get("train_loss", [])
    val_loss = history_data.get("val_loss", [])
    series = (train_acc, val_acc, train_loss, val_loss)
    if any(len(values) != len(epochs) for values in series):
        return None

    # Combine into long-format dataframe for Altair
    records = []
    for i, ep in enumerate(epochs):
        records.append({"Epoch": ep, "Chỉ số": "Train Accuracy", "Giá trị": train_acc[i], "Nhóm": "Độ chính xác (Accuracy)"})
        records.append({"Epoch": ep, "Chỉ số": "Validation Accuracy", "Giá trị": val_acc[i], "Nhóm": "Độ chính xác (Accuracy)"})
        records.append({"Epoch": ep, "Chỉ số": "Train Loss", "Giá trị": train_loss[i], "Nhóm": "Hàm mất mát (Loss)"})
        records.append({"Epoch": ep, "Chỉ số": "Validation Loss", "Giá trị": val_loss[i], "Nhóm": "Hàm mất mát (Loss)"})

    df = pd.DataFrame(records)

    color_scale = alt.Scale(
        domain=["Train Accuracy", "Validation Accuracy", "Train Loss", "Validation Loss"],
        range=["#2E7D32", "#1565C0", "#E65100", "#C62828"],
    )

    chart = (
        alt.Chart(df)
        .mark_line(point=alt.OverlayMarkDef(filled=True, size=24))
        .encode(
            x=alt.X("Epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=5)),
            y=alt.Y("Giá trị:Q", title="Giá trị Metric (0.0 - 2.0)", scale=alt.Scale(domain=[0.0, 2.0])),
            color=alt.Color("Chỉ số:N", scale=color_scale, legend=alt.Legend(orient="top", title=None)),
            tooltip=[
                alt.Tooltip("Epoch:Q", title="Epoch"),
                alt.Tooltip("Chỉ số:N", title="Chỉ số"),
                alt.Tooltip("Giá trị:Q", title="Giá trị", format=".4f"),
            ],
        )
        .properties(height=260)
        .interactive()
    )

    return chart


def create_confusion_matrix_chart(
    model_name: str = "MobileNetV2",
    custom_matrix: Optional[List[List[int]]] = None,
    custom_labels: Optional[List[str]] = None,
) -> Optional[alt.Chart]:
    """Create an interactive Confusion Matrix Heatmap matching the target UI.

    Args:
        model_name: Model identifier.
        custom_matrix: Optional 2D matrix of values.
        custom_labels: Optional list of class names.

    Returns:
        Altair Chart object.
    """
    if not custom_labels or not custom_matrix:
        return None
    labels = custom_labels
    matrix = custom_matrix
    if len(matrix) != len(labels) or any(len(row) != len(labels) for row in matrix):
        return None

    records = []
    for i, true_l in enumerate(labels):
        for j, pred_l in enumerate(labels):
            val = matrix[i][j] if i < len(matrix) and j < len(matrix[i]) else 0
            records.append({
                "True Label": true_l,
                "Predicted Label": pred_l,
                "Tỷ lệ (%)": val,
            })

    df = pd.DataFrame(records)

    base = alt.Chart(df).encode(
        x=alt.X("Predicted Label:O", title="Predicted Label", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("True Label:O", title="True Label"),
    )

    heatmap = base.mark_rect().encode(
        color=alt.Color(
            "Tỷ lệ (%):Q",
            scale=alt.Scale(scheme="blues", domain=[0, 100]),
            legend=alt.Legend(title="Thang %"),
        ),
        tooltip=[
            alt.Tooltip("True Label:O", title="Nhãn thực tế"),
            alt.Tooltip("Predicted Label:O", title="Dự đoán"),
            alt.Tooltip("Tỷ lệ (%):Q", title="Tỷ lệ", format=".1f"),
        ],
    )

    text = base.mark_text(baseline="middle", fontSize=11, fontWeight=600).encode(
        text=alt.Text("Tỷ lệ (%):Q", format=".0f"),
        color=alt.condition(
            alt.datum["Tỷ lệ (%)"] > 50,
            alt.value("#FFFFFF"),
            alt.value("#0F172A"),
        ),
    )

    return (heatmap + text).properties(height=260)


def create_crop_distribution_chart(crop_counts: Optional[Dict[str, int]] = None) -> alt.Chart:
    """Create an interactive bar chart of crop distributions across the 14 species.

    Args:
        crop_counts: Optional mapping of crop name -> sample count.

    Returns:
        Altair Chart object.
    """
    if not crop_counts:
        return None
    counts = crop_counts

    records = [
        {"Cây trồng": k, "Số lượng": v, "Hiển thị": f"{v/1000:.1f}K"}
        for k, v in counts.items()
    ]

    df = pd.DataFrame(records)

    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Cây trồng:N", title=None, sort=None, axis=alt.Axis(labelAngle=-45, labelFontSize=10)),
            y=alt.Y("Số lượng:Q", title="Số lượng ảnh", axis=alt.Axis(format="~s")),
            color=alt.Color(
                "Cây trồng:N",
                scale=alt.Scale(scheme="tableau20"),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Cây trồng:N", title="Loài cây"),
                alt.Tooltip("Số lượng:Q", title="Số lượng mẫu", format=","),
            ],
        )
        .properties(height=200)
    )

    return chart

