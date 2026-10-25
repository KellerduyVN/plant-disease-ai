"""MobileNetV2 transfer-learning builder. No weights download happens implicitly here."""


def build_mobilenetv2(num_classes, input_shape=(224, 224, 3), dropout=0.30,
                      weights=None, freeze_backbone=True):
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("TensorFlow is required to build MobileNetV2.") from exc
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=input_shape, include_top=False, weights=weights)
    backbone.trainable = not freeze_backbone
    inputs = tf.keras.Input(shape=input_shape, name="rgb_image")
    x = backbone(inputs, training=False if freeze_backbone else None)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_pool")(x)
    x = tf.keras.layers.Dropout(dropout, name="dropout")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="class_probabilities")(x)
    model = tf.keras.Model(inputs, outputs, name="plant_disease_mobilenetv2")
    model.backbone_name = backbone.name
    return model
