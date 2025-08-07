import tensorflow as tf
import matplotlib.pyplot as plt
from typing import Union, Tuple
import numpy as np


def dataset_to_numpy(
    dataset: tf.data.Dataset, max_samples: Union[int, None] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Converts a batched tf.data.Dataset into NumPy arrays, optionally subsampling.

    **NOTE**: subsampling relies on the data in the Dataset being shuffled.

    Args:
        dataset (tf.data.Dataset): A dataset yielding (images, labels).
            **NOTE**: subsampling relies on the data in the Dataset being shuffled.
        max_samples (int, optional): Maximum number of samples to convert.

    Returns:
        Tuple of NumPy arrays: (x, y)
    """

    x_list, y_list = [], []
    count = 0

    for batch_x, batch_y in dataset:
        x_np = batch_x.numpy()
        y_np = batch_y.numpy()

        if max_samples is not None and count + len(x_np) > max_samples:
            remaining = max_samples - count
            x_list.append(x_np[:remaining])
            y_list.append(y_np[:remaining])
            break
        else:
            x_list.append(x_np)
            y_list.append(y_np)
            count += len(x_np)

    x = np.concatenate(x_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    return x, y


# NOT TESTED
def visualize_sample(dataset: tf.data.Dataset, random: None | int = None):
    """
    given a tf.data.Dataset (images, labels), visualizes a sample from it.

    Ignore the warning, as it's related to the specific normalization.

    Args:
        dataset (tf.data.Dataset): each data being (images, labels)
        random (None | int): if the dataset is not shuffled, it will sample the same image.
            This will shuffle the dataset only for sampling. If you enter None, it won't.
            But if you want the shuffling, you must enter a number. For example if you enter
            100, it will select a random sample from the first 100 samples of the dataset.
    """
    if random:
        dataset = dataset.shuffle(buffer_size=random)

    for batch in dataset.take(1):
        images, labels = batch  # type: ignore

        # Select first image from the batch
        image = images[0].numpy()  # Shape: (224, 224, 3)

        plt.imshow(image)
        plt.title(f"Label: {labels[0].numpy()}")
        plt.axis("off")
        plt.show()
