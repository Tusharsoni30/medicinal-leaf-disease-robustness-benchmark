# Field-Level Disease Recognition in Medicinal Leaves

A leakage-controlled benchmark of twelve deep-learning models for recognising
diseases on medicinal-plant leaves, with tests for field robustness, early
infection, image-source bias and deployment cost.

**Authors:** Tushar Soni, Tanuj Tanmay Patel and Animesh Singh, School of Computing Science and Engineering, VIT Bhopal University

**Status:** manuscript in preparation (IEEE conference format)

---

## Why this project exists

Leaf-disease models in published work often report 97 to 99 percent accuracy.
Those numbers usually come from clean, lab-style photos, and they drop sharply
on real field photos. We wanted to know three things for medicinal plants:

1. How much accuracy survives when the photo is noisy, blurred, compressed or badly lit?
2. Does a model that wins on clean images also win in the field?
3. What does each model actually cost to run on a cheap CPU, before and after INT8 compression?

## Main findings

- On clean test images, all eleven pretrained models scored between 95.9 and 98.4 percent.
- Under image corruptions the models never saw in training, the same models
  scored between 62.0 and 78.1 percent. Clean accuracy did not predict this ranking.
- The most robust model was a fusion of MobileNetV2 and ResNet-50 (78.1 percent).
  DeiT-Tiny came second (75.2 percent) at about a fifth of its size.
- Corruptions that were used during training cost only 2 to 5 points. New ones
  cost 20 to 38 points. Testing robustness with the training augmentations
  overstates field readiness.
- INT8 quantisation cost six models at most 1.2 points, but broke four others
  (MobileNetV3-Small, DenseNet-121, MobileViT-S and EfficientNet-B0 lost 41 to 91 points).

![Clean vs unseen-corruption accuracy](robustness.png)

## Results

All numbers are percentages on the frozen 3,577-image test set, seed 42.
"Unseen" is the accuracy under corruptions never used in training, averaged over
three severities. Latency is the median of 100 single-image runs on one CPU thread.

| Model | Params (M) | Clean | Unseen | Early recall | FP32 ms | INT8 MB | INT8 loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fusion (MobileNetV2 + ResNet-50) | 26.06 | 97.93 | 78.13 | 96.4 | 151.1 | 26.94 | 1.0 |
| DeiT-Tiny | 5.54 | 96.59 | 75.17 | 98.8 | 50.4 | 6.14 | 0.2 |
| DenseNet-121 | 7.05 | 97.34 | 72.88 | 97.6 | 1254.1\* | 8.08 | 90.7 |
| InceptionV3 | 21.99 | 97.57 | 72.42 | 95.2 | 96.9 | 22.44 | 0.0 |
| EfficientNet-B0 | 4.13 | 98.38 | 71.98 | 100.0 | 15.6 | 4.94 | 40.9 |
| VGG16-BN | 134.67 | 98.18 | 68.89 | 98.8 | 507.5 | 134.90 | 1.0 |
| MobileViT-S | 5.00 | 97.65 | 67.62 | 97.6 | 73.7 | 5.89 | 77.4 |
| ResNet-18 | 11.23 | 96.09 | 66.72 | 96.4 | 88.3 | 11.35 | 1.2 |
| MobileNetV3-Large | 4.33 | 96.98 | 64.42 | 98.8 | 7.0 | 4.82 | 11.6 |
| MobileNetV3-Small | 1.62 | 95.95 | 64.34 | 94.0 | 4.2 | 1.96 | 91.0 |
| MobileNetV2 | 2.35 | 97.60 | 62.03 | 97.6 | 14.5 | 2.72 | 5.4 |
| LightCNN (ours) | 0.078 | 74.62 | 36.22 | 73.5 | 1.0 | 0.15 | 0.95 |

\* Confirmed in a repeat run (about 1,050 ms, against 79 ms for InceptionV3). DenseNet-121 runs unusually slowly in FP32 on one CPU thread, so MACs alone are a poor guide to latency.

Which model to use depends on the device:

- Phone: DeiT-Tiny. Close to the most robust model, 50 ms per image, and it survives INT8.
- Phone or server where robustness matters most: the fusion model.
- When catching early infections matters most: EfficientNet-B0, but run it in
  FP32 or FP16, never INT8.
- Microcontroller: LightCNN is the only one that fits, but at 74.6 percent it is
  not good enough on its own yet.

## Data

Two public datasets were merged. The images themselves are not included in this
repository; download them from the original sources.

| Dataset | Images | Used for |
|---|---:|---|
| AI-MedLeafX, Mendeley Data | 10,858 | Disease classes for camphor, haritaki, neem and sojina |
| DIMPSAR, leaf subset | 6,900 | Healthy medicinal species |
| DIMPSAR, plant subset | 5,945 | Healthy medicinal species |

AI-MedLeafX: doi 10.17632/zz7r5y4dc6.1. DIMPSAR: doi 10.17632/748f8jkphb.3.

Cleaning steps, in order:

1. Merged species names that were spelled differently (for example tulsi and tulasi).
2. Removed 185 exact duplicate files (MD5 hash).
3. Grouped near-duplicate photos using a 64-bit difference hash, with a Hamming
   distance of 2 or less, and union-find. This gave 1,069 groups.
4. Split 202 groups that mixed different labels.
5. Split by group, not by image (70/15/15), so the same photo never appears in
   both training and test. Training was capped at 600 images per class.

Final dataset: 23,199 images, 98 classes. Train 16,121, validation 3,501, test 3,577.
An extra set of 83 hand-picked early-infection images sits inside the test split.

## Method in brief

- Models: eleven ImageNet-pretrained models from timm plus LightCNN, a 78K-parameter
  depthwise-separable CNN trained from scratch.
- Training: AdamW, cosine schedule with two warm-up epochs, label smoothing 0.1,
  class-balanced sampling, early stopping on validation macro-F1, 224 x 224 input,
  up to 30 epochs (40 for LightCNN), NVIDIA T4, mixed precision.
- Seen corruptions (also used in training): brightness and contrast, motion blur, shadow.
- Unseen corruptions (never used in training): Gaussian noise, JPEG compression,
  defocus blur, colour-temperature shift, low resolution.
- Deployment: ONNX export (opset 17), static INT8 with ONNX Runtime (QDQ,
  per-channel weights, 256 calibration images), latency on one CPU thread.
- Explainability: Grad-CAM on the last convolutional stage.

## How to reproduce

Everything runs in Google Colab from `plant_disease_v2.ipynb`. Results are saved to
Google Drive, and training can resume after a disconnect.

1. Put the two dataset zip files in Google Drive under `PlantDiseaseProject/data/raw/`
   and check the paths in cell 2.
2. Choose Runtime > Change runtime type > T4 GPU.
3. Run cells 1 to 4. Skip cell 5 after the first run (the split is already saved).
4. Run cells 6 and 7, then the cache cell, then cells 8 to 13.
5. Run cells 13b, 13c and 13d, then cell 14b with `PHASE = "gpu"`.
   Each model takes roughly 1 to 2 hours on a T4. If Colab disconnects, run the
   same cells again and training continues from the last finished epoch.
6. For the CPU measurements, switch to a CPU runtime, repeat steps 3 and 4, and run
   cell 14b with `PHASE = "cpu"`. This takes about 2 to 3 hours for all models.
7. Run cell 15 for the summary table. Cells 16 (confusion matrices) and 18
   (DeiT-Tiny attention maps) are optional.

Main outputs, all under `PlantDiseaseProject/v2/` on Drive:

| Path | Contents |
|---|---|
| `splits.csv` | The frozen train, validation and test split |
| `results.csv` | One row per model with every metric |
| `checkpoints/` | Best model weights for each model |
| `reports/` | Training history for each model |
| `gradcam/` | Grad-CAM images |
| `confusion/` | Confusion matrices (cell 16) |

## Repository layout

```
plant_disease_v2.ipynb   main notebook
splits.csv               frozen data split
results.csv              final results for all twelve models
robustness.png           clean vs unseen-corruption chart
README.md / README.pdf   this document
```

## Limitations

- Each model was trained once, with one seed. Differences under one point are not reliable.
- The corruptions are synthetic. No real outdoor phone photos have been tested yet.
- Only four species have disease classes, and the early-infection set has 83 images.
- Sojina and drumstick are the same species (Moringa oleifera) but are separate classes here.
- The DIMPSAR plant subset already contains some augmented copies, and rotated or
  flipped copies are not caught by the duplicate check.
- Latency was measured on a shared cloud CPU, not on a phone.

## Acknowledgements

Thanks to the creators of the AI-MedLeafX and DIMPSAR datasets, and to
Dr. Vipin Jain for guidance.
