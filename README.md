# Medicinal Leaf Disease Recognition: A Leakage-Controlled Robustness Benchmark

This repository accompanies the study **“Lightweight Deep Learning for Field-Level Disease Recognition in Medicinal Leaves: A Leakage-Controlled Robustness Benchmark.”** It records the dataset preparation, model comparison and deployment measurements described in the paper.

The study looks beyond accuracy on clean test images. It compares twelve architectures under clean conditions, image corruptions seen and not seen during training, an early-symptom subset, source-wise evaluation and static INT8 quantisation.

> **Status note:** The results below are transcribed from the latest paper version. DenseNet-121 FP32 latency is marked for re-measurement in the paper. The experiments use one training seed and synthetic corruptions; the paper does not claim validation on an independent real-field smartphone dataset.

## Dataset

The benchmark combines two public datasets. The counts below are the counts reported in the paper.

| Source | Images | Content described in the paper |
|---|---:|---|
| AI-MedLeafX | 10,858 | Four species; healthy and diseased classes |
| DIMPSAR, leaf subset | 6,900 | Healthy single-leaf images |
| DIMPSAR, plant subset | 5,945 | Healthy whole-plant images |
| **Total before cleaning** | **23,703** | |
| **After de-duplication** | **23,199** | **98 classes** |

The final label set covers approximately 88 distinct species. Classes with fewer than 20 images were removed. The paper notes that disease classes are available for only four species; the merged benchmark should therefore not be interpreted as having disease labels for all species represented in DIMPSAR.

### Data preparation and split

The preparation procedure described in the paper is:

1. Normalise class names and merge known aliases using a manually checked lookup table.
2. Remove exact duplicates using MD5 hashes (185 images were reported as removed at this stage).
3. Compute 64-bit difference hashes (dHash). Candidate near-duplicate pairs are linked at Hamming distance 2 or less, then grouped using union–find. The procedure produced 1,069 near-duplicate groups.
4. Handle 202 groups containing mixed labels by splitting them by label, as described in the paper.
5. Assign groups to training, validation and test partitions using a class-stratified target ratio of approximately 70/15/15. The same split is used for all models.

| Split | Images | Share of final set |
|---|---:|---:|
| Training | 16,121 | 69.49% |
| Validation | 3,501 | 15.09% |
| Testing | 3,577 | 15.42% |
| **Total** | **23,199** | **100%** |

Training images were capped at 600 per class; validation and test sets were left complete. The percentages are approximate because the split is performed by groups.

**Dataset note:** Obtain the source datasets from their original publishers and check their terms before redistribution. Do not add copies of source images to this repository unless the relevant licences permit it. Also document the label verification used for the DIMPSAR images when publishing the data-preparation code.

## Models

Twelve architectures are compared:

| Group | Models |
|---|---|
| Mobile CNNs | MobileNetV2, MobileNetV3-Small, MobileNetV3-Large, EfficientNet-B0 |
| Other CNNs | ResNet-18, DenseNet-121, InceptionV3, VGG16-BN |
| Transformer / attention models | DeiT-Tiny, MobileViT-S |
| Custom and fusion models | LightCNN (custom model); Fusion (MobileNetV2 + ResNet-50) |

Pretrained models use ImageNet weights through the `timm` library and are fine-tuned with a 98-class classifier. LightCNN is trained from scratch and has 78K parameters. The fusion model concatenates pooled features from MobileNetV2 and ResNet-50.

## Training setup

The paper reports the following common training setup:

- Input size: 224 × 224 pixels.
- Optimiser: AdamW, weight decay 0.05.
- Loss: cross-entropy with label smoothing of 0.1.
- Learning-rate schedule: two-epoch linear warm-up followed by cosine decay.
- Class-balanced sampler: classes are sampled with equal probability.
- Augmentation: random resized crop (scale 0.6–1.0), flips, rotation up to 20 degrees, colour jitter, and the three seen corruption types.
- Early stopping: retain the checkpoint with the best validation macro-F1; stop after eight epochs without improvement.
- Training limit: up to 30 epochs (40 for LightCNN).
- Hardware stated in the paper: NVIDIA T4 GPU; mixed precision; random seed 42.

Learning rates and batch sizes vary by architecture as specified in the paper. The learning rates are 5 × 10⁻⁴ for the MobileNet models, EfficientNet-B0 and ResNet-18; 3 × 10⁻⁴ for the other pretrained models; 1 × 10⁻⁴ for VGG16-BN; and 3 × 10⁻³ for LightCNN. Batch size is 64, reduced to 32 for DenseNet-121, InceptionV3, VGG16-BN and the fusion model.

## Evaluation

The evaluation uses the frozen test split and reports accuracy, macro-F1, corruption accuracy, early-symptom metrics, per-source accuracy and deployment measurements.

### Corruption protocol

| Family | Corruptions | Used during training? |
|---|---|---|
| Seen | Brightness/contrast change, motion blur, cast shadow | Yes |
| Unseen | Gaussian noise, JPEG compression, defocus blur, colour-temperature shift, low resolution | No |

Each test image is modified using two corruptions from a family at severity levels 1–3. The corruption inputs are seeded so models are evaluated on the same altered images. Corrupted accuracy in the result table is averaged across severities 1–3. The unseen-corruption drop is the clean accuracy minus the average unseen-corruption accuracy, in percentage points.

### Early-symptom subset

The paper uses 83 test images hand-selected as showing the first visible symptoms. **Early recall** means an exact disease-class prediction on this subset. **Early detection** means predicting any diseased class, even if the exact disease class is incorrect. This is early symptomatic recognition; it is not pre-symptomatic detection.

### Deployment and explainability

Models are exported to ONNX opset 17 and statically quantised using ONNX Runtime in QDQ format, with per-channel weights and 256 calibration images from the validation set. Latency is the median of 100 single-image runs on one CPU thread after 20 warm-up runs. Grad-CAM is applied to the last convolutional stage of CNN models and is used as a qualitative analysis tool.

## Results

The following values reproduce Tables III and IV in the latest paper version. Accuracies and recall/detection values are percentages. The unseen-corruption drop and domain gap are percentage points.

### Classification and robustness results

| Model | Params (M) | Clean acc. | Macro-F1 | Seen corr. | Unseen corr. | Unseen drop | Early recall | Early detect. | Domain gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fusion (MobileNetV2 + ResNet-50) | 26.06 | 97.93 | 98.39 | 94.50 | **78.13** | 19.80 | 96.4 | 98.8 | 2.6 |
| DeiT-Tiny | 5.54 | 96.59 | 96.34 | 93.17 | **75.17** | 21.41 | 98.8 | 100.0 | 4.9 |
| DenseNet-121 | 7.05 | 97.34 | 97.23 | 94.42 | 72.88 | 24.46 | 97.6 | 100.0 | 3.4 |
| InceptionV3 | 21.99 | 97.57 | 97.47 | 94.43 | 72.42 | 25.15 | 95.2 | 98.8 | 3.2 |
| EfficientNet-B0 | 4.13 | **98.38** | 98.02 | **95.89** | 71.98 | 26.40 | **100.0** | **100.0** | **1.7** |
| VGG16-BN | 134.67 | 98.18 | 97.91 | 95.77 | 68.89 | 29.29 | 98.8 | 100.0 | 2.7 |
| MobileViT-S | 5.00 | 97.65 | 97.32 | 93.55 | 67.62 | 30.03 | 97.6 | 100.0 | 3.6 |
| ResNet-18 | 11.23 | 96.09 | 96.23 | 91.69 | 66.72 | 29.36 | 96.4 | 97.6 | 4.8 |
| MobileNetV3-Large | 4.33 | 96.98 | 97.31 | 93.60 | 64.42 | 32.56 | 98.8 | 98.8 | 5.8 |
| MobileNetV3-Small | 1.62 | 95.95 | 95.90 | 92.61 | 64.34 | 31.61 | 94.0 | 96.4 | 6.3 |
| MobileNetV2 | 2.35 | 97.60 | 97.76 | 94.47 | 62.03 | 35.57 | 97.6 | 100.0 | 5.1 |
| LightCNN (proposed) | 0.078 | 74.62 | 71.69 | 69.50 | 36.22 | 38.39 | 73.5 | 83.1 | 33.9 |

*Corruption accuracies are averaged over severities 1–3. Domain gap is the best-minus-worst per-source accuracy for labels present in more than one source.*

### Deployment measurements

| Model | MACs (M) | INT8 size (MB) | FP32 latency (ms) | INT8 latency (ms) | INT8 accuracy loss (points) |
|---|---:|---:|---:|---:|---:|
| LightCNN (proposed) | 22 | 0.15 | 1.04 | 1.97 | 0.95 |
| MobileNetV3-Small | 56 | 1.96 | 4.2 | 10.3 | 91.0 |
| MobileNetV2 | 300 | 2.72 | 14.5 | 11.7 | 5.4 |
| EfficientNet-B0 | 385 | 4.94 | 15.6 | 22.3 | 40.9 |
| MobileNetV3-Large | 215 | 4.82 | 7.0 | 11.1 | 11.6 |
| MobileViT-S | 1,525 | 5.89 | 73.7 | 73.2 | 77.4 |
| DeiT-Tiny | 1,257 | 6.14 | 50.4 | 82.0 | 0.2 |
| DenseNet-121 | 2,833 | 8.08 | **1,254.1*** | 93.9 | 90.7 |
| ResNet-18 | 1,824 | 11.35 | 88.3 | 35.9 | 1.2 |
| InceptionV3 | 2,836 | 22.44 | 96.9 | 67.6 | 0.0 |
| Fusion | 4,409 | 26.94 | 151.1 | 97.9 | 1.0 |
| VGG16-BN | 15,494 | 134.90 | 507.5 | 297.5 | 1.0 |

*The paper flags DenseNet-121 FP32 latency (1,254.1 ms) as unusually slow compared with models of similar cost and says it is being re-measured. Treat this value as provisional.*

INT8 accuracy loss is the number of clean-accuracy percentage points lost after quantisation. The measurements were taken on a shared cloud CPU, so the absolute latency values may differ on other machines.

### Best result by criterion

| Criterion | Model | Result reported in the paper |
|---|---|---|
| Clean accuracy | EfficientNet-B0 | 98.38% |
| Unseen-corruption accuracy | Fusion | 78.13% |
| Robustness among models under 10M parameters | DeiT-Tiny | 75.17% (5.5M parameters) |
| Early-symptom exact-class recall | EfficientNet-B0 | 100% (83/83) |
| Source consistency | EfficientNet-B0 | 1.7-point domain gap |
| Speed and model size (reported comparison) | LightCNN | 1.04 ms FP32 latency; 0.15 MB INT8 size |
| INT8 accuracy retention | InceptionV3 | 0.0-point loss |
| INT8 speed-up | ResNet-18 | 2.5× faster after quantisation |

The paper's model-selection discussion identifies DeiT-Tiny as a possible smartphone balance: 75.17% unseen-corruption accuracy, 98.8% early recall, 50.4 ms FP32 latency and 6.14 MB INT8 size. The fusion model has the highest unseen-corruption accuracy but is larger and slower. EfficientNet-B0 leads on clean accuracy, early-symptom recall and source consistency, but loses 40.9 points after INT8 quantisation. LightCNN is very small, but its classification accuracy is much lower than the pretrained models.

## Grad-CAM observations

The paper shows Grad-CAM maps for the fusion model, EfficientNet-B0, MobileNetV2 and LightCNN on four diseased leaves, comparing clean images with images under unseen corruption. The authors report that the fusion model and EfficientNet-B0 generally keep activations on the leaf blade, while MobileNetV2 and LightCNN show more sensitivity to noise or background in some examples. These four examples are illustrative only; they do not establish lesion-level reasoning or prove the overall robustness results.

## Limitations reported in the paper

- Each model was trained with one random seed, so small differences should not be treated as definitive rankings.
- Corruptions are synthetic; an independent real-field smartphone test set is not included.
- Only four species have disease classes, and the early-symptom subset contains 83 images.
- Sojina (Moringa oleifera) and drumstick appear as separate healthy classes even though they refer to the same species.
- The DIMPSAR plant subset already contains augmented copies that perceptual hashing may not detect.
- Latency was measured on a shared cloud CPU rather than on a phone or edge device.
- DenseNet-121 FP32 latency is still being re-measured.

## Repository contents

The following is a suggested organisation. Keep it aligned with the files actually committed to the repository; do not leave empty or planned folders looking like completed code.

```text
medicinal-leaf-disease-robustness-benchmark/
├── README.md
├── requirements.txt
├── configs/
├── dataset/
│   └── split_files/
├── models/
├── training/
├── evaluation/
│   ├── robustness.py
│   ├── early_detection.py
│   └── gradcam.py
├── quantization/
├── results/
└── figures/
```

## Reproducibility and data availability

The paper describes the training settings, corruption protocol, evaluation metrics and deployment procedure. To make the repository reproducible, add the actual source code, configuration files, split manifests, dependency versions and instructions for obtaining the source datasets. Do not publish source images or pretrained weights unless their licences and redistribution terms allow it.

The paper reports a fixed random seed of 42. Its reported model comparisons are single-seed results; the repository should not imply multi-seed validation unless those additional runs are performed and documented.

## References

The dataset sources cited in the paper are:

1. M. F. Ferdous et al., “AI-MedLeafX: A large-scale computer vision dataset for medicinal plant diagnosis,” *Data in Brief*, vol. 62, Art. no. 111945, 2025. [https://doi.org/10.1016/j.dib.2025.111945](https://doi.org/10.1016/j.dib.2025.111945)
2. B. R. Pushpa and N. Shobha Rani, “DIMPSAR: Dataset for Indian medicinal plant species analysis and recognition,” *Data in Brief*, vol. 49, Art. no. 109388, 2023. [https://doi.org/10.1016/j.dib.2023.109388](https://doi.org/10.1016/j.dib.2023.109388)

Additional model, robustness, quantisation and Grad-CAM references are listed in the conference paper.

## Citation

If you use the benchmark or its implementation, cite the associated paper once its publication details are available:

> “Lightweight Deep Learning for Field-Level Disease Recognition in Medicinal Leaves: A Leakage-Controlled Robustness Benchmark.”

Publication details will be added after the paper's status and citation information are finalised.
