# 🚦 Traffic Sign Classifier (GTSRB)

[![tests](https://github.com/SUBHAM09713/traffic-sign-classifier/actions/workflows/tests.yml/badge.svg)](https://github.com/SUBHAM09713/traffic-sign-classifier/actions/workflows/tests.yml)

> **Highlights**
> - A compact CNN (293k parameters) that recognises **43 kinds of German traffic signs**: **99.0% accuracy** on the official 12,630-image test set
> - **Leak-free validation:** the training set has ~30 near-identical frames of every physical sign, so a random validation split scores **99.97%** and says almost nothing. Splitting by sign gives 98.95%, which matches the real test score (99.08%)
> - Compares no augmentation vs. augmentation vs. augmentation + class-balanced loss, and tests robustness to **dark, blurry and noisy** images (noise drops accuracy to **76%**)
> - Trained on a 4 GB laptop GPU, about 2 minutes per model
>
> **Tech:** Python · PyTorch · torchvision · NumPy · matplotlib · pytest

## Data

[GTSRB](https://pytorch.org/vision/stable/generated/torchvision.datasets.GTSRB.html) (German Traffic Sign Recognition Benchmark, Stallkamp et al., 2012), downloaded with `torchvision.datasets.GTSRB`: 26,640 training and 12,630 test photos of 43 sign types, resized to 48×48.

![classes](assets/classes.png)

Two properties of this dataset shape the whole project:
- **Tracks, not independent photos.** Each physical sign was filmed as a track of ~30 frames while driving past. Two frames from the same track are near-duplicates. So the validation set (15%) is made of **whole tracks**: 22,650 training images, 3,990 validation images, and no sign appears on both sides.
- **Class imbalance.** The commonest class has 14× the training images of the rarest (1,260 vs 90 after the split).

![class counts](assets/class_counts.png)

## Model and training

- **CNN:** three blocks of two 3×3 convolutions + batch norm + ReLU + max-pool (32 → 64 → 128 channels), then global average pooling, dropout 0.3 and a linear layer. 293,003 parameters.
- **Augmentation** (on the GPU): random rotation ±15°, scale 0.9–1.1, shift ±10%, brightness and contrast. **No horizontal flips**: a flipped "Turn left ahead" is a different sign, "Turn right ahead".
- **Balanced loss:** class weights ∝ 1/√(class count), so rare signs count more.
- AdamW, one-cycle learning rate, label smoothing 0.05, batch 128, 15 epochs. The best epoch is chosen on the track-split validation set.

## Results (official test set, 12,630 images)

| Model | Validation (track split) | **Test accuracy** | Test macro-F1 | Worst class F1 |
|---|---|---|---|---|
| No augmentation | 98.57% | 98.74% | 0.984 | 0.861 |
| Augmentation | 98.95% | **99.08%** | **0.985** | 0.884 |
| Augmentation + balanced loss | **99.10%** | 99.02% | 0.984 | 0.880 |

![training curves](assets/training_curves.png)

- **Augmentation helps** (+0.34 points), and makes training smoother.
- **The balanced loss didn't help.** It had the best validation score, so it's the model saved in `results/`, but on the test set it is no better than plain augmentation (0.06 points lower, i.e. 8 images). With 90+ training images for even the rarest class, the imbalance isn't severe enough for re-weighting to matter. Single runs, one seed each: differences under ~0.2 points are noise.

### How much does a leaky validation split lie?

Same recipe (augmentation), only the validation split changed:

| Validation split | Validation accuracy | Real test accuracy |
|---|---|---|
| Random images (near-duplicates leak) | **99.97%** | 99.08% |
| Whole tracks held out | 98.95% | 99.08% |

The random split claims a near-perfect model and couldn't tell good models from bad ones. The track split predicts the test score within 0.1 points.

### Where it fails

![mistakes](assets/mistakes.png)

Most mistakes are on photos that are very dark, washed out by sunlight, or tiny and blurry: hard for people too. The most common confusions:

| True sign | Predicted | Count |
|---|---|---|
| Bumpy road | Road work | 24 |
| Ahead only | Roundabout | 10 |
| General caution | Double curve | 7 |
| Wild animals crossing | Dangerous curve right | 6 |
| Priority road | No vehicles | 6 |

All are similar shapes (triangle or circle) with a small symbol in the middle that becomes a few pixels at 48×48. The weakest classes (Bumpy road F1 0.88, Roundabout 0.88) are also among the rarest (150–210 training images).

### Robustness check

The test set again, after changing every image (selected model):

| Condition | Accuracy |
|---|---|
| Original | 99.0% |
| Darkened (×0.4 brightness) | 98.0% |
| Blurred (5×5 Gaussian) | 98.6% |
| Random noise (σ = 0.08) | **75.9%** |

Brightness and blur changes are covered by the augmentation and barely matter. **Pixel noise was never in training and costs 23 points.** A camera with a noisy sensor at night could break this model, so noise augmentation would be the next thing to add.

## Run it

```bash
git clone https://github.com/SUBHAM09713/traffic-sign-classifier.git
cd traffic-sign-classifier
python -m pip install -r requirements.txt
pytest -q                          # split, model, augmentation and a tiny learning test
python -m src.train --epochs 15    # downloads GTSRB (~300 MB), trains 4 models (~10 min on a 4 GB GPU)
```

The trained weights are in `results/signnet.pt` (1.2 MB): `SignNet().load_state_dict(torch.load("results/signnet.pt"))`.

## Project structure

```
├── src/
│   ├── data.py     # GTSRB loading, track-based split, class names
│   ├── model.py    # SignNet CNN, GPU augmentation
│   ├── train.py    # experiments, leakage check, robustness tests
│   └── plots.py
├── results/        # metrics.json, history.json, signnet.pt, confusion matrix
└── tests/
```

## Author

**Subham Tirkey** · [GitHub](https://github.com/SUBHAM09713) · [LinkedIn](https://www.linkedin.com/in/subham-tirkey-0bba392a6/)
