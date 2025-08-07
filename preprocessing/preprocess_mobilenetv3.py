import tensorflow as tf


def preprocess_mobilenetv3(img: tf.Tensor) -> tf.Tensor:
    """
    Expects unnormalized FLOAT32
    """

    img = tf.image.resize(img, [224, 224])
    # normalize to [-1, 1]
    img = (img / 127.5) - 1.0  # type: ignore

    return img


def default_augment(image: tf.Tensor) -> tf.Tensor:
    """
    Expects [0.0-255.0] FLOAT32
    """

    # Random brightness (adjust delta: 0.1 * 255 = 25.5)
    image = tf.image.random_brightness(image, max_delta=25.5)  # type: ignore

    # Random contrast (same multiplicative factors)
    image = tf.image.random_contrast(image, lower=0.9, upper=1.1)  # type: ignore

    # Hue/saturation require [0.0,1.0] range
    image_01 = image / 255.0  # type: ignore # Convert to [0.0,1.0]
    image_01 = tf.image.random_hue(image_01, max_delta=0.05)
    image_01 = tf.image.random_saturation(image_01, lower=0.9, upper=1.1)
    image = image_01 * 255.0  # type: ignore # Back to [0.0,255.0]

    # Gaussian noise (adjust stddev: 0.01 * 255 = 2.55)
    image = image + tf.random.normal(tf.shape(image), mean=0.0, stddev=2.55)

    # Clip to valid range [0, 255]
    image = tf.clip_by_value(image, 0.0, 255.0)  # type: ignore

    return image
