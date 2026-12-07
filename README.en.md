# Joystick Detection with YOLO11

[Leer en español](README.md)

Fine-tuning of **YOLO11** to detect a class that COCO does not have: the *joystick* (PlayStation or Xbox controller). It covers dataset building and annotation, an out-of-the-box baseline, a comparison of two model sizes, and error analysis on images outside the dataset.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nicocarrero/deteccion-joysticks-yolo11/blob/main/deteccion_joysticks_yolo11.ipynb)

![Final model detections on the test images](docs/01_detecciones_test.jpg)

*Final model detections on the 4 test images. It includes visible errors (an imprecise box and a false positive): with a test set this small, the metrics are only indicative.*

*The notebook and the written analysis are in Spanish.*

## The problem

A COCO pre-trained detector does not know the "joystick" class: on several images it detects nothing and, when there are more objects in the scene, it confuses the controller with other classes such as `remote`. It has to be trained on custom data.

![Baseline without fine-tuning](docs/02_baseline_sin_finetuning.jpg)

## Dataset

- **44 original images**, hand-annotated in Roboflow with a single `Joystick` class (no distinction of brand or model). It includes partially occluded cases and different scales and orientations.
- 70 / 20 / 10 split: 31 train, 9 validation and 4 test images.
- Augmentation (train only): resize to 640×640, horizontal and vertical flips, rotation and brightness variation. The final training set has 75 images and 89 instances.

## Experiment

Two configurations were trained for 100 epochs at `imgsz=640`, changing **only the model size** to keep the comparison clean:

| Configuration | Parameters | Precision | Recall | mAP@50 | mAP@50-95 |
|---|:---:|:---:|:---:|:---:|:---:|
| A: `yolo11n` (nano) | 2.6 M | 0.794 | 0.889 | **0.871** | **0.504** |
| B: `yolo11s` (small) | 9.4 M | 0.852 | 0.644 | 0.722 | 0.465 |

*Metrics on the validation set (9 images), using the best weights of each run.*

![Training curves: configuration A (top) and B (bottom)](docs/03_curvas_entrenamiento.png)

**The smaller model won.** `yolo11s` has about 3.6× more parameters to fit with the same few examples, and it shows: unstable validation and 13 false positives against 7 hits in its confusion matrix. With this dataset the bottleneck is the data, not the architecture.

![Confusion matrices: A (left) and B (right)](docs/04_matrices_confusion.png)

## Final result (`yolo11n` model, test set)

| Precision | Recall | mAP@50 | mAP@50-95 |
|:---:|:---:|:---:|:---:|
| 0.968 | 0.750 | 0.746 | 0.489 |

## What happens with real-world images ("in the wild")

The model was tried on photos that are neither in the dataset nor in the test set:

![In-the-wild images](docs/05_in_the_wild.jpg)

- **It works well** with clear joysticks and simple backgrounds: confidence from 0.91 to 0.95.
- **False positives** with similarly shaped objects, such as an old TV screen or a piece of furniture.
- **It fails** with busy backgrounds or occlusion: low confidence and a distorted box in the worst case.

The gap between a "controlled scene" and a "real scene" is what you would expect with so few training images.

## Limitations

- **Very small dataset:** the test set has 4 images, so a single detection changes the metrics a lot. The numbers are useful to compare configurations, not as a performance guarantee.
- Model selection was done on validation (9 images) and the test set was used only once, but both sets are small.
- A single class and one dominant kind of scene: the object is large and covers about 42% of the image on average.

## Next steps

- Expand the dataset, especially with busy scenes, occlusion and "confusable" objects.
- Error-targeted augmentation: simulated occlusion and compositions with distractor objects.
- Split the class into PlayStation and Xbox.
- Try `yolo11s` with more regularization or more epochs.

## How to run

1. Open the notebook in Colab with the badge above and choose a **GPU** runtime.
2. Run the cells in order. The dataset downloads by itself from this repository's Releases section (v1.0), and the "in the wild" images from a public Drive folder. No account or credentials are needed.

## Stack

Python · Ultralytics YOLO11 · Roboflow · supervision · pandas · matplotlib · Google Colab
