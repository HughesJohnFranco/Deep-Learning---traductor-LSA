import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def temporal_cnn_block(x, filters, kernel_size, dilation):
    x = layers.Conv1D(
        filters,
        kernel_size,
        padding="causal",
        dilation_rate=dilation,
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.SpatialDropout1D(0.1)(x)
    return x


@tf.keras.utils.register_keras_serializable()
class AttentionPooling(layers.Layer):
    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.w = layers.Dense(units, activation="tanh")
        self.v = layers.Dense(1, activation=None)

    def call(self, x, mask=None):
        # x: (B, T, H)
        score = self.v(self.w(x))  # (B, T, 1)
        weights = tf.nn.softmax(score, axis=1)
        context = tf.reduce_sum(weights * x, axis=1)
        return context

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"units": self.units})
        return cfg


def build_model(T, F, n_classes: int):
    inp = layers.Input(shape=(T, F))
    x = temporal_cnn_block(inp, 128, 5, dilation=1)
    x = temporal_cnn_block(x, 128, 5, dilation=2)
    x = temporal_cnn_block(x, 128, 5, dilation=4)

    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(x)
    x = layers.Bidirectional(layers.GRU(128, return_sequences=True))(x)

    x = AttentionPooling(128)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    out = layers.Dense(n_classes, activation="softmax")(x)

    model = keras.Model(inputs=inp, outputs=out)
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
