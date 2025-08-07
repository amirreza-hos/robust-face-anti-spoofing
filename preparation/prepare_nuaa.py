from kagglehub import dataset_download
import numpy as np
import tensorflow as tf

from typing import Tuple, Union, Callable, Optional

# TODO sometimes throws error in the initial run.
def prepare_nuaa(
    batch_size=16,
    preprocessing_fn: Optional[Callable] = None,
    train_augmentation_fn: Optional[Callable] = None,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """
    This preparation is specific to NUAA dataset as distributed at:
    https://www.kaggle.com/datasets/aleksandrpikul222/nuaaaa

    Loads the dataset, prepares it for tf.data, returns tf.data.Dataset.

    returns train, val, test datasets.
    """

    # load the dataset
    try:
        dataset_path = dataset_download("aleksandrpikul222/nuaaaa")
    except Exception as e:
        print("Dataset Download Failed")
        raise

    # Split val to val/test
    (val_client, val_imposter), (test_client, test_imposter) = _split_dataset(
        client_file=f"{dataset_path}/raw/client_test_raw.txt",
        imposter_file=f"{dataset_path}/raw/imposter_test_raw.txt",
        test_ratio=0.2,
    )

    train_dataset = _create_dataset(
        client_file=f"{dataset_path}/raw/client_train_raw.txt",
        imposter_file=f"{dataset_path}/raw/imposter_train_raw.txt",
        batch_size=batch_size,
        preprocessing_fn=preprocessing_fn,
        shuffle=True,
        augmentation_fn=train_augmentation_fn,
        repeat=2,
    )

    val_dataset = _create_dataset(
        client_file=val_client,
        imposter_file=val_imposter,
        batch_size=batch_size,
        preprocessing_fn=preprocessing_fn,
        shuffle=False,
        augmentation_fn=None,
    )

    test_dataset = _create_dataset(
        client_file=test_client,
        imposter_file=test_imposter,
        batch_size=batch_size,
        preprocessing_fn=preprocessing_fn,
        shuffle=True,  # because you might want to test only on a few batches
        augmentation_fn=None,
    )

    return train_dataset, val_dataset, test_dataset


def _split_dataset(
    client_file: str, imposter_file: str, test_ratio=0.2, random_seed=42
):
    """
    NUAA dataset only has `train/val` splits. This function splits `val` to `val/test`.
    """
    with open(client_file, "r") as f:
        client_files = f.read().splitlines()
    with open(imposter_file, "r") as f:
        imposter_files = f.read().splitlines()

    # Shuffle the files
    np.random.seed(random_seed)
    np.random.shuffle(client_files)
    np.random.shuffle(imposter_files)

    # Split clients
    split_idx = int(len(client_files) * (1 - test_ratio))
    client_val = client_files[:split_idx]
    client_test = client_files[split_idx:]

    # Split imposters
    split_idx = int(len(imposter_files) * (1 - test_ratio))
    imposter_val = imposter_files[:split_idx]
    imposter_test = imposter_files[split_idx:]

    return (client_val, imposter_val), (client_test, imposter_test)


def _create_dataset(
    client_file: Union[str, list[str]],
    imposter_file: Union[str, list[str]],
    batch_size=8,
    shuffle=False,
    preprocessing_fn: Optional[Callable] = None,
    augmentation_fn: Optional[Callable] = None,
    repeat: Optional[int] = None,
) -> tf.data.Dataset:
    """
    Reads data off the client_file and imposter_file,
    Creates a tf.data dataset with optional augmentations.

    Parameters
    ----------
    client_file : str or list
        Either path to the file containing url of images, or list of url of images
    imposter_file : str or list
        Either path to the file containing url of images, or list of url of images
    """

    if isinstance(client_file, str) and isinstance(imposter_file, str):
        with open(client_file, "r") as f:
            client_files = f.read().splitlines()
        with open(imposter_file, "r") as f:
            imposter_files = f.read().splitlines()
    elif isinstance(client_file, list) and isinstance(imposter_file, list):
        client_files = client_file
        imposter_files = imposter_file
    else:
        raise TypeError("Input must be either string or list of strings")

    file_paths = client_files + imposter_files
    dataset_len = len(file_paths)

    # create one hot encoding labels
    """
    [[0., 1.], real
     [1., 0.], spoof
    """
    labels = tf.concat(
        [tf.ones((len(client_files), 1)), tf.zeros((len(imposter_files), 1))], axis=0
    )
    labels = tf.one_hot(tf.cast(labels[:, 0], tf.int32), depth=2)  # type: ignore

    def load_and_preprocess_image(file_path, label):
        # Load and decode image
        img = tf.io.read_file(file_path)
        img = tf.image.decode_jpeg(img, channels=3)  # type: ignore
        img = tf.cast(img, tf.float32)

        # Apply augmentations if provided
        # Input is NOT normalized yet, input is FLOAT32
        if augmentation_fn:
            img = augmentation_fn(img)

        if preprocessing_fn:
            img = preprocessing_fn(img)

        return img, label

    dataset = tf.data.Dataset.from_tensor_slices((file_paths, labels))
    if shuffle:
        dataset = dataset.shuffle(dataset_len, reshuffle_each_iteration=True)

    dataset = dataset.map(
        load_and_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE
    )
    if repeat:
        dataset = dataset.repeat(repeat)
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    
    return dataset
