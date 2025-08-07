import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import CategoricalCrossentropy


def create_callbacks(
    save_weights_path: str | None = None,
    save_best_only=True,
    early_stopping_monitor="val_auc",
    early_stopping_patience=5,
    reduce_lr_monitor="val_auc",
    reduce_lr_patience=3,
    reduce_lr_factor=0.5,
    reduce_lr_min=1e-6,
):
    """
    Wrapper for EarlyStopping, ReduceLROnPlateau, and ModelCheckpoint.

    Args:
        save_weights_path (str | None): if you'd like to store the trained weights
        save_best_only (bool): whether to only save the best weights
        early_stopping_monitor (str): Note that the given argument must be present in models metrics
        reduce_lr_monitor (str): Note that the given argument must be present in models metrics
    """

    callbacks = []

    callbacks.append(
        EarlyStopping(
            monitor=early_stopping_monitor,
            patience=early_stopping_patience,
            mode="max",
            restore_best_weights=True,
            verbose=1,
        )
    )

    callbacks.append(
        ReduceLROnPlateau(
            monitor=reduce_lr_monitor,
            factor=reduce_lr_factor,
            patience=reduce_lr_patience,
            mode="max",
            min_lr=reduce_lr_min,
            verbose=1,
        )
    )

    if save_weights_path:
        callbacks.append(
            ModelCheckpoint(
                filepath=save_weights_path,
                save_weights_only=True,
                save_best_only=save_best_only,
                verbose=1,
            )
        )

    return callbacks


def compile_model(
    model: tf.keras.Model, # type: ignore
    load_weights_path: str | None = None,
    optimizer=Adam(),
    initial_learning_rate=1e-4,
    loss_fn=CategoricalCrossentropy(from_logits=True),
    metrics=["accuracy", tf.keras.metrics.AUC(name="auc")], # type: ignore
):
    """
    Wrapper for `model.compile` and `model.load_weights`

    Args:
        load_weights_path (str | None): if you'd like train from a checkpoint.
            Note that weights must match the given model architecture.
        loss_fn: depends on the head of your model and the labels.
            CategoricalCrossentropy for one hot encoded data.
            SparseCategoricalCrossentropy for numerical categories.
            from_logits=True if you didn't use softmax as the final activation
        metrics: default is 'accuracy' and 'auc', which is common for FAS.
    """

    optimizer.learning_rate = initial_learning_rate
    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=metrics,
    )

    if load_weights_path:
        model.load_weights(load_weights_path)


def train_model(
    model: tf.keras.Model, # type: ignore
    train_dataset: tf.data.Dataset,
    val_dataset: tf.data.Dataset,
    callbacks: list,
    # Train Parameters
    epochs=20,
    initial_epoch=0,
):
    """
    Given a model and datasets, trains the model with certain callbacks and arguments.

    Args:
        initial_epoch: if you're training from a checkpoint on the same data,
            it's better to set the initial_epoch to the last/best epoch of the checkpoint.
    """

    history = model.fit(
        train_dataset,
        epochs=epochs,
        initial_epoch=initial_epoch,
        validation_data=val_dataset,
        callbacks=callbacks,
    )

    # TODO optional plot

    return history


def predict():
    pass
