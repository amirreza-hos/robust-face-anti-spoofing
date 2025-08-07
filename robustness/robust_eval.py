import tensorflow as tf
import numpy as np

from art.estimators.classification import KerasClassifier
from art.attacks.evasion import ProjectedGradientDescent

# https://github.com/Trusted-AI/adversarial-robustness-toolbox/blob/main/notebooks/adversarial_training_mnist.ipynb
# https://adversarial-robustness-toolbox.readthedocs.io/en/latest/modules/attacks/evasion.html#projected-gradient-descent-pgd


def evaluate_robustness_pgd(
    x: np.ndarray,
    y: np.ndarray,
    model: tf.keras.Model,  # type: ignore
    epsilon: float = 8 / 255,
    eps_step: float = 0.01,
    max_iter: int = 10,
    input_range=(0, 1),
    batch_size=32,
):
    """
    Given a TF/Keras model, and a dataset, uses AutoAttack to evaluate adversarial robustness.
    `ProjectedGradientDescent` Wrapper.

    Args:
        x:
        y:
        model (tf.keras.Model): TF/Keras model With Dense(2) output WITHOUT any activation.
        epsilon (float): maximum allowed perturbation
        eps_step (float):
        max_iter (int):
        input_range: range of your data, ex. (-1, 1) for MobileNetV3 (depends on your preprocessing)
    """
    # TODO receive more arguments from the user, flexible for different heads
    classifier = KerasClassifier(clip_values=input_range, model=model, use_logits=True)

    attacker = ProjectedGradientDescent(
        estimator=classifier,
        norm="inf",
        eps=epsilon,
        eps_step=eps_step,
        batch_size=batch_size,
        max_iter=max_iter,
        verbose=False,
    )
    x_adv = attacker.generate(x, y)

    x_adv_pred = np.argmax(classifier.predict(x_adv), axis=1)
    nb_correct_adv_pred = np.sum(x_adv_pred == np.argmax(y, axis=1))

    print(f"predicted classes (if they're all the same, that's a problem): {x_adv_pred}")
    print("Adversarial test data:")
    print("Correctly classified: {}".format(nb_correct_adv_pred))
    print("Incorrectly classified: {}".format(len(x_adv) - nb_correct_adv_pred))
    print(f"Error Rate: {1 - (nb_correct_adv_pred/len(x_adv))}")
