# Clothing Image Classification with a CNN

A convolutional neural network (TensorFlow/Keras) that sorts grayscale clothing photos into 10
categories, trained on the **Fashion-MNIST** dataset. It reaches **90.2% accuracy** on 10,000
held-out test images, and goes beyond a single accuracy number to show *where* it succeeds and fails.

> Built for OSU's Applied Deep Learning course by [Connor Radding](https://github.com/connorradding).

<!-- Tip: export the accuracy plot and confusion matrix from the notebook and drop them in a /docs
     folder, then embed them here — recruiters skim images first:
![Confusion matrix](docs/confusion_matrix.png) -->

## What it does

Given a 28×28 grayscale image, the model predicts one of ten clothing classes:

`T-shirt/top · Trouser · Pullover · Dress · Coat · Sandal · Shirt · Sneaker · Bag · Ankle boot`

Instead of memorizing individual pictures, the network learns reusable visual cues (a bag's compact
shape, a sandal's thin straps, the two long legs of trousers) so it can classify images it has never
seen. The project also digs into the *mistakes* — which classes get confused, and why.

## Results

| Metric | Value |
| --- | --- |
| **Test accuracy** | **90.2%** (test loss 0.2946) |
| Weighted F1-score | 0.90 |
| Test set | 10,000 images (1,000 per class) |

- **Strongest classes:** Trouser, Sandal, Bag, Ankle boot, Sneaker — visually distinct shapes.
- **Weakest class:** Shirt (F1 0.73) — it overlaps heavily with T-shirt/top, Coat, and Pullover, so
  most errors are confusions *among upper-body garments*. The confusion matrix makes this pattern
  clear and shows the model's mistakes are "reasonable" (a coat read as a pullover, not as a sandal).
- Mild overfitting only: training accuracy finished ~0.93, validation ~0.91.

## Dataset

[Fashion-MNIST](https://keras.io/api/datasets/fashion_mnist/) — 60,000 training + 10,000 test images,
28×28 grayscale, 10 balanced classes. Already labeled and bundled with Keras.

**Preprocessing:** cast pixels to `float32` and scale to `[0, 1]` (`/255`), add a channel dimension
(`28×28×1` for the conv layers), and hold out 20% of the training set for validation. Integer labels
are kept as-is (paired with sparse categorical crossentropy — no one-hot encoding needed).

## Model

A compact CNN (~225K trainable parameters): two convolution + max-pooling stages to learn image
features, then a dense classifier head with dropout for regularization.

| Layer | Output shape | Params |
| --- | --- | --- |
| Conv2D (32 filters, 3×3, ReLU) | 26×26×32 | 320 |
| MaxPooling2D | 13×13×32 | 0 |
| Conv2D (64 filters, 3×3, ReLU) | 11×11×64 | 18,496 |
| MaxPooling2D | 5×5×64 | 0 |
| Flatten | 1600 | 0 |
| Dense (128, ReLU) | 128 | 204,928 |
| Dropout (0.3) | 128 | 0 |
| Dense (10, Softmax) | 10 | 1,290 |
| **Total** | | **225,034** |

**Training:** Adam optimizer, sparse categorical crossentropy loss, batch size 64, 10 epochs.

## Run it

```bash
pip install tensorflow numpy matplotlib scikit-learn
python train.py          # or: jupyter notebook clothing_cnn.ipynb
```

Fashion-MNIST downloads automatically through Keras on first run — no manual dataset setup.
<!-- Update the filename above to match your actual script/notebook. -->

## Tech

Python · TensorFlow / Keras · NumPy · scikit-learn (classification report & confusion matrix) ·
Matplotlib (accuracy plots)

## Key takeaway

Computers can learn genuinely useful visual patterns from small images — but they still stumble when
items look alike. Reading the per-class metrics and confusion matrix (not just the headline accuracy)
is what turns a score into an understanding of the model's actual strengths and blind spots.
