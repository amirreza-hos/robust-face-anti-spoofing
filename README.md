# Robust Face Anti Spoofing 😊

**Robust Face Anti-Spoofing** is a **training pipeline** for lightweight (**CNN-based**) face anti-spoofing on **RGB images**, with **adversarial robustness** in **TensorFlow/Keras**.

![example showing an spoof sample and a adversarial spoof sample and how the normal classifier and adversarially robust classifier classified them.](/readme/example1.png)
![example showing an live sample and a adversarial live sample and how the normal classifier and adversarially robust classifier classified them.](/readme/example2.png)

*Images are from the [NUAA dataset](https://www.kaggle.com/datasets/aleksandrpikul222/nuaaaa).*

This is **NOT a complete solution** to face anti-spoofing or adversarial robustness—not even close. It is intended to serve as a **baseline**.

The default model (MobileNetV3), trained on the default dataset (NUAA), has **weak generalization**. That means it performs as expected only when the input is similar to the training data.

Please consider contributing to improve this library—by adding more models, better defenses, optimized hyperparameters, etc.

## How to Use

1. **Clone this repository** into your working environment.

2. **Install the required packages**
 
(A typical Google Colab or Anaconda environment is sufficient, with just a few extra packages needed.)

```python
# Colab already includes most requirements, except the following:
!pip install adversarial-robustness-toolbox
!pip install --upgrade keras==3.10.0
```

3. **Run the pipeline**

The full pipeline includes the following steps:

**Data Preparation → Model → Training → Evaluation → Adversarial Training → Adversarial Evaluation**

```python
# Example: Run this in a Google Colab environment
!PYTHONPATH=/content/robust-face-anti-spoofing \
python /content/robust-face-anti-spoofing/pipelines/pipeline_mobilenetv3_nuaa.py \
--save_weights_path "/path/to/mobilenetv3.weights.h5" \
--save_robust_weights_path "/path/to/robust-mobilenetv3.weights.h5" \
--train \
--eval_after_train \
--robust_eval_before \
--robust_train \
--robust_eval_after \
--eval_after_robust_train
```

You can **skip any step** by omitting its corresponding flag. 

You can also **load pre-trained weights** using:

```python
--load_weights_path "/path/to/mobilenetv3.weights.h5"
```

## What This Pipeline provides

This pipeline is designed as a **modular wrapper** around existing APIs, making it easy to customize and adapt for your own needs.

### Data Preparation & Preprocessing

```python
from preparation.prepare_nuaa import prepare_nuaa
from preprocessing.preprocess_mobilenetv3 import (
    preprocess_mobilenetv3,
    default_augment,
)

# Prepares https://www.kaggle.com/datasets/aleksandrpikul222/nuaaaa
# Loads, transforms, preprocesses, and augments the data
train_dataset, val_dataset, test_dataset = prepare_nuaa(
    batch_size=32,
    preprocessing_fn=preprocess_mobilenetv3,
    train_augmentation_fn=default_augment,
)
```
***⚠️ NOTE: Most datasets, including the one used in this library, do not allow commercial use.***

***💡 Tip: Data augmentation improves both face anti-spoofing accuracy and adversarial robustness.***

***💡 Tip: Training on your own private data carries potential privacy risks. (Look into privacy-focused adversarial machine learning attacks.)***

### Model & Training

```python
# Wrapper for `tensorflow.keras.applications.MobileNetV3Large`
model = build_mobilenetv3(
    input_shape=(224, 224, 3),
    weights="imagenet",
    freeze_batchnorm=True,
    nb_classes=2,
)
# Wrapper for `model.compile`
compile_model(
    model,
    load_weights_path=load_weights_path,
)
```
```python
# Wrapper for `tensorflow.keras.callbacks`
callbacks = create_callbacks(
    early_stopping_patience=5,
    reduce_lr_patience=3,
    reduce_lr_factor=0.5,
    reduce_lr_min=1e-6,
)
# Wrapper for `model.fit`
history = train_model(model, train_dataset, val_dataset, callbacks)
```
***💡 Tip: Using different architectures and hyperparameters can make white-box attacks more difficult.***

***💡 Tip: Online learning (updating the model with incoming data in real time) may introduce model poisoning risks—malicious users could poison your model with harmful data.***

### Evaluation

```python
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
```

### Face Anti Spoofing **Inference**

A `model.predict` wrapper with configurable thresholds. Not implemented yet.

### **Adversarial Training**

```python
# Wrapper for `ProjectedGradientDescent` and `AdversarialTrainer`
train_robustness_pgd(
    train_x,
    train_y,
    model,
    epsilon=8 / 255,
    input_range=(0, 1),
    max_iter=5,
    epochs=20,
    ratio=0.5,
)
```

***💡 Tip: Using different adversarial attacks and training configurations increases white-box robustness.***

### **Adversarial Evaluation**

```python
# Wrapper for `ProjectedGradientDescent` evaluation
evaluate_robustness_pgd(
    test_x,
    test_y,
    model,
    epsilon=8 / 255,
    input_range=(0, 1),
    max_iter=5,
)
```

***⚠️ Note: Do not rely solely on the evaluation scores—different adversarial attacks yield different results. Evaluation metrics can vary significantly depending on the type, strength, and configuration of the attack.***

## TODO

☑️ All modules (eval, prepare, robust, etc.) should support both one-hot encoded and sparse/integer encoded labels.

☑️ Face Detection -> Face Anti Spoofing Pipeline

☑️ CDCN Model Integration

☑️ Privacy-Friendly Training Methods

☑️ TFLite Export & Inference

☑️ OpenVINO Export & Inference (using Keras)

☑️ Video Pipeline Support