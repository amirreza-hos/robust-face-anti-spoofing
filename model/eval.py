import numpy as np
from sklearn.metrics import roc_curve
import tensorflow as tf

from typing import Tuple


def evaluate():
    """
    Given a tf.data.Dataset and a model with its specific inference func, evaluates it.
    """


def _get_scores_and_labels(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Given a batched tf.data.Dataset and a model,
    Extracts true_labels and pred_scores.

    Args:
        model (predicting one hot encoding)
        dataset: batched tf.data.Dataset (images, labels - one hot encoding)

    Returns:
        true_labels: true binary labels (1 for attack, 0 for bona fide)
        pred_scores: predicted probability for attack class
    """
    true_labels_list = []
    pred_scores_list = []

    for batch in dataset:
        images = batch[0] # type: ignore
        labels = batch[1] # type: ignore # [0, 1] real, [1, 0] spoof
        labels[:, 0]

        true_labels_list.append(tf.cast(labels[:, 0], tf.int32))
        pred_scores_list.append(model.predict(images, verbose=0)[:, 0])
        

    true_labels: tf.Tensor = tf.concat(true_labels_list, axis=0)
    pred_scores: tf.Tensor = tf.concat(pred_scores_list, axis=0)
    return true_labels, pred_scores


def calculate_eer(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
) -> Tuple[float, float]:
    """
    Given a batched tf.data.Dataset and a model,
    Calculates EER.

    Returns:
        eer: Equal Error Rate
        eer_threshold: threshold at EER
        best_apcer_threshold: threshold minimizing APCER
    """
    true_labels, pred_scores = _get_scores_and_labels(model, dataset)

    # expects Attack to be Positive, so:
    # False Positive Rate: mistakenly classified real as attack (BAD USER EXPERIENCE)
    # True Positive Rate: correctly classified attack as attack (GOOD)
    fpr, tpr, thresholds = roc_curve(true_labels.numpy(), pred_scores.numpy(), pos_label=1)
    # False Negative Rate: mistakenly classified attack as real (SECURITY THREAT)
    fnr = 1 - tpr

    # EER is where FPR and FNR are almost equal, so:
    # you take the difference
    abs_diffs = tf.abs(fpr - fnr)
    # you find the index where the difference is minimum
    idx_eer = tf.argmin(abs_diffs).numpy()
    # then you calc the point in that index
    eer = float((fpr[idx_eer] + fnr[idx_eer]) / 2)
    eer_threshold = float(thresholds[idx_eer])

    return eer, eer_threshold


def calculate_acer_apcer_bpcer(
    model: tf.keras.Model, dataset: tf.data.Dataset, threshold: float
) -> Tuple[float, float, float]:
    """
    Given a batched tf.data.Dataset and a model,
    Calculate ACER, APCER, BPCER at a given threshold.

    Args:
        model (predicting one hot encoding)
        dataset: batched tf.data.Dataset (images, labels - one hot encoding)
        threshold: float threshold on attack score
            If you set 0.4, if the model is 40% sure it's an attack and 60% sure it's real,
            it will still classify as an attack.

    Returns:
        acer: average classification error rate
        apcer: attack presentation classification error rate
        bpcer: bona fide presentation classification error rate
    """
    labels, scores = _get_scores_and_labels(model, dataset)
    preds = tf.cast(scores >= threshold, tf.int32)

    attack_mask = tf.equal(labels, 1)
    bona_mask = tf.equal(labels, 0)

    apcer = tf.reduce_sum(tf.cast(tf.logical_and(attack_mask, preds == 0), tf.float32)) / \
            tf.maximum(1.0, tf.reduce_sum(tf.cast(attack_mask, tf.float32)))

    bpcer = tf.reduce_sum(tf.cast(tf.logical_and(bona_mask, preds == 1), tf.float32)) / \
            tf.maximum(1.0, tf.reduce_sum(tf.cast(bona_mask, tf.float32)))

    acer = (apcer + bpcer) / 2

    return float(acer), float(apcer), float(bpcer)
