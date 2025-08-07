import tensorflow as tf
import numpy as np

from art.estimators.classification import KerasClassifier
from art.attacks.evasion import ProjectedGradientDescent
from art.defences.trainer  import AdversarialTrainer

# https://github.com/Trusted-AI/adversarial-robustness-toolbox/blob/main/notebooks/adversarial_training_mnist.ipynb
# https://adversarial-robustness-toolbox.readthedocs.io/en/latest/modules/attacks/evasion.html#projected-gradient-descent-pgd
# https://adversarial-robustness-toolbox.readthedocs.io/en/latest/modules/defences/trainer.html#adversarial-training


def train_robustness_pgd(
    x_train: np.ndarray,
    y_train: np.ndarray,
    model: tf.keras.Model,  # type: ignore
    save_robust_weights_path: str | None = None,
    epsilon: float = 8 / 255,
    eps_step: float = 0.01,
    max_iter: int = 10,
    input_range=(0, 1),
    batch_size=32,
    epochs=10,
    ratio=1.0
):
    """
    `AdversarialTrainer` Wrapper.
    """
    robust_classifier = KerasClassifier(clip_values=input_range, model=model, use_logits=True)

    attacker = ProjectedGradientDescent(
        estimator=robust_classifier,
        norm="inf",
        eps=epsilon,
        eps_step=eps_step,
        # batch_size=batch_size,
        max_iter=max_iter,
        verbose=False,
    )

    trainer = AdversarialTrainer(robust_classifier, attacker, ratio=ratio)
    trainer.fit(x_train, y_train, nb_epochs=epochs, batch_size=batch_size)

    if save_robust_weights_path:
        trainer.classifier.model.save_weights(save_robust_weights_path) # type: ignore

    return robust_classifier
