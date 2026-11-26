"""Create report-ready training curves from Kaggle history JSON artifacts."""

import json
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    source = Path("artifacts/kaggle_bridge/kernel_output_v8/tomato_corn_14")
    output = Path("artifacts/evaluation/tomato_corn_14")
    output.mkdir(parents=True, exist_ok=True)
    histories = {
        "CNN": json.loads((source / "cnn_tomato_corn_14_history.json").read_text(encoding="utf-8")),
        "MobileNetV2": json.loads((source / "mobilenetv2_tomato_corn_14_history.json").read_text(encoding="utf-8")),
    }
    for metric, validation_metric, title, filename in [
        ("accuracy", "val_accuracy", "Training and validation accuracy", "training_accuracy_curves.png"),
        ("loss", "val_loss", "Training and validation loss", "training_loss_curves.png"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True)
        for name, history in histories.items():
            epochs = range(1, len(history[metric]) + 1)
            axes[0].plot(epochs, history[metric], marker="o", label=name)
            axes[1].plot(epochs, history[validation_metric], marker="o", label=name)
        axes[0].set_title(f"Training {metric}")
        axes[1].set_title(f"Validation {metric}")
        for axis in axes:
            axis.set_xlabel("Epoch")
            axis.set_ylabel(metric.title())
            axis.grid(alpha=0.25)
            axis.legend()
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)
    print(f"Created curves in {output}")


if __name__ == "__main__":
    main()
