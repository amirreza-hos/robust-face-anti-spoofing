import tensorflow as tf
from tensorflow.keras.applications import MobileNetV3Large
from tensorflow.keras import layers, models

from typing import Literal


def build_mobilenetv3(
    input_shape=(224, 224, 3),
    weights: Literal["imagenet"] | None = "imagenet",
    freeze_batchnorm=True,
    nb_classes=2,
) -> tf.keras.Model:
    """
    Builds a model with MobileNetV3Large backbone and Dense(2) head.
    The default values are set to do transfer learning on 'imagenet' weights.

    Args:
        input_shape: must be (224, 224, 3) if you're using 'imagenet'
        weights ('imagenet' | None): Use 'imagenet' weights or train from scratch
            If you have a few data, it's better to use 'imagenet' and do transfer learning.
        freeze_batchnorm (bool): whether to freeze BatchNorm layer.
            If you're doing transfer learning on 'imagenet' with small data very different than 'imagenet', keep it enabled.
        nb_classes (int): keep it `2` if your labels are spoof/live.
    """

    base_model = MobileNetV3Large(
        input_shape=input_shape,
        include_top=False,
        weights=weights,
        pooling="avg",
    )

    if freeze_batchnorm:
        for layer in base_model.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False

    inputs = layers.Input(shape=input_shape)
    x = base_model(inputs)
    outputs = layers.Dense(nb_classes)(x)
    model = models.Model(inputs, outputs)

    return model
