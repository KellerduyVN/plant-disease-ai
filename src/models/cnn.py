"""CNN baseline model builder. TensorFlow is imported only when invoked."""


def build_cnn(num_classes, input_shape=(224, 224, 3), dropout=0.30):
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("TensorFlow is required to build CNN; install it in the active environment.") from exc
    inputs = tf.keras.Input(shape=input_shape, name="rgb_image")
    x = inputs
    for index, filters in enumerate((32, 64, 128), start=1):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False,
                                   name=f"conv{index}")(x)
        x = tf.keras.layers.BatchNormalization(name=f"bn{index}")(x)
        x = tf.keras.layers.Activation("relu", name=f"relu{index}")(x)
        x = tf.keras.layers.MaxPooling2D(name=f"pool{index}")(x)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_pool")(x)
    x = tf.keras.layers.Dropout(dropout, name="dropout")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="class_probabilities")(x)
    return tf.keras.Model(inputs, outputs, name="plant_disease_cnn")
