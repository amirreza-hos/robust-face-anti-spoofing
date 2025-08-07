from preparation.utils import dataset_to_numpy
from preparation.prepare_nuaa import prepare_nuaa
from preprocessing.preprocess_mobilenetv3 import (
    preprocess_mobilenetv3,
    default_augment,
)
from model.mobilenetv3 import build_mobilenetv3
from model.utils import compile_model, create_callbacks, train_model
from model import eval
from robustness.robust_eval import evaluate_robustness_pgd
from robustness.robust_train import train_robustness_pgd

import argparse


def train_robust_mobilenetv3_nuaa(
    load_weights_path: str | None = None,
    save_weights_path: str | None = None,
    save_robust_weights_path: str | None = None,
    train=True,
    eval_after_train=True,
    robust_eval_before=True,
    robust_train=True,
    robust_eval_after=True,
    eval_after_robust_train=True,
):
    """
    Args:
        load_weights_path (str | None): if you'd like train from a checkpoint.
            Note that weights must match the given model architecture.
        save_weights_path (str | None): if you'd like to store the trained weights
    """

    train_dataset, val_dataset, test_dataset = prepare_nuaa(
        batch_size=32,
        preprocessing_fn=preprocess_mobilenetv3,
        train_augmentation_fn=default_augment,
    )

    # because we're fine tuning with a dataset very different than ImageNet,
    # and because we have small dataset with with small batches,
    # it's better to freeze batchnorm layers.
    model = build_mobilenetv3(
        input_shape=(224, 224, 3),
        weights="imagenet",
        freeze_batchnorm=True,
        nb_classes=2,
    )
    compile_model(
        model,
        load_weights_path=load_weights_path,
    )

    if train:
        callbacks = create_callbacks(
            save_weights_path=save_weights_path,
            save_best_only=True,
            early_stopping_monitor="val_auc",
            early_stopping_patience=5,
            reduce_lr_monitor="val_auc",
            reduce_lr_patience=3,
            reduce_lr_factor=0.5,
            reduce_lr_min=1e-6,
        )
        history = train_model(model, train_dataset, val_dataset, callbacks)

    if eval_after_train:
        # Calculate the EER (find balanced threshold)
        eer, eer_thresh = eval.calculate_eer(model, test_dataset)
        print(f"EER: {eer:.4f} at threshold {eer_thresh:.4f}")
        # Evaluate the model
        acer_balance, apcer_balance, bpcer_balance = eval.calculate_acer_apcer_bpcer(
            model, test_dataset, eer_thresh
        )
        print(
            f"At EER (balance) threshold: ACER={acer_balance:.4f}, APCER={apcer_balance:.4f}, BPCER={bpcer_balance:.4f}"
        )

    # evaluate Adversarial Robustness, before Adversarial Training
    if robust_eval_before:
        test_x, test_y = dataset_to_numpy(test_dataset, max_samples=100)
        evaluate_robustness_pgd(
            test_x,
            test_y,
            model,
            epsilon=16 / 255,
            input_range=(-1, 1),
            max_iter=5,  # decrease for faster results (although weaker attacks)
        )
        del test_x, test_y

    # Adversarial Trarining
    if robust_train:
        train_x, train_y = dataset_to_numpy(train_dataset, max_samples=1000)
        robust_model = train_robustness_pgd(
            train_x,
            train_y,
            model,
            epsilon=16 / 255,
            input_range=(-1, 1),
            max_iter=5,
            epochs=20,
            save_robust_weights_path=save_robust_weights_path,
            ratio=0.5,
        )
        del train_x, train_y

    # evaluate Adversarial Robustness, after Adversarial Training
    if robust_eval_after:
        test_x, test_y = dataset_to_numpy(test_dataset, max_samples=100)
        evaluate_robustness_pgd(
            test_x,
            test_y,
            model,
            epsilon=16 / 255,
            input_range=(-1, 1),
            max_iter=5,  # decrease for faster results (although weaker attacks)
        )
        del test_x, test_y

    # evaluate the model, after Adversarial Training
    if eval_after_robust_train:
        # Calculate the EER (find balanced threshold)
        eer, eer_thresh = eval.calculate_eer(model, test_dataset)
        print(f"EER: {eer:.4f} at threshold {eer_thresh:.4f}")
        # Evaluate the model
        acer_balance, apcer_balance, bpcer_balance = eval.calculate_acer_apcer_bpcer(
            model, test_dataset, eer_thresh
        )
        print(
            f"At EER (balance) threshold: ACER={acer_balance:.4f}, APCER={apcer_balance:.4f}, BPCER={bpcer_balance:.4f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train robust MobileNetV3 on NUAA")

    parser.add_argument("--load_weights_path", type=str, default=None)
    parser.add_argument("--save_weights_path", type=str, default=None)
    parser.add_argument("--save_robust_weights_path", type=str, default=None)

    # TODO get initial epoch as well

    # Boolean flags (use --flag to set True, omit to keep False)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--eval_after_train", action="store_true")
    parser.add_argument("--robust_eval_before", action="store_true")
    parser.add_argument("--robust_train", action="store_true")
    parser.add_argument("--robust_eval_after", action="store_true")
    parser.add_argument("--eval_after_robust_train", action="store_true")

    args = parser.parse_args()

    train_robust_mobilenetv3_nuaa(
        load_weights_path=args.load_weights_path,
        save_weights_path=args.save_weights_path,
        save_robust_weights_path=args.save_robust_weights_path,
        train=args.train,
        eval_after_train=args.eval_after_train,
        robust_eval_before=args.robust_eval_before,
        robust_train=args.robust_train,
        robust_eval_after=args.robust_eval_after,
        eval_after_robust_train=args.eval_after_robust_train,
    )

# Usage:
# python pipeline_mobilenetv3_nuaa.py --save_weights_path "checkpoints/ckpt" --train --eval_after_train \
# --robust_eval_before --robust_train --robust_eval_after --eval_after_robust_train

# Usage 2:
# python pipeline_mobilenetv3_nuaa.py --load_weights_path "checkpoints/ckpt" \
# --robust_eval_before --robust_train --robust_eval_after --eval_after_robust_train
