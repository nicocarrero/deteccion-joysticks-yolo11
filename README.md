# Detección de joysticks con YOLO11

[Read in English](README.en.md)

Fine-tuning de **YOLO11** para detectar una clase que COCO no tiene: el *joystick* (control de PlayStation o Xbox). Incluye armado y anotación del dataset, línea de base sin entrenar, comparación de dos tamaños de modelo y análisis de errores sobre imágenes fuera del dataset.

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nicocarrero/deteccion-joysticks-yolo11/blob/main/deteccion_joysticks_yolo11.ipynb)

![Detecciones del modelo final sobre las imágenes de test](docs/01_detecciones_test.jpg)

*Detecciones del modelo final sobre las 4 imágenes de test. Incluye errores visibles (una caja imprecisa y un falso positivo): con un test tan chico, las métricas son orientativas.*

## El problema

Un detector pre-entrenado en COCO no conoce la clase "joystick": en varias imágenes no detecta nada y, cuando hay más objetos en escena, lo confunde con otras clases como `remote` (control remoto). Hay que entrenarlo con datos propios.

![Línea de base sin fine-tuning](docs/02_baseline_sin_finetuning.jpg)

## Dataset

- **44 imágenes originales**, anotadas a mano en Roboflow con una única clase `Joystick` (sin distinguir marca ni modelo). Incluye casos parcialmente ocluidos, de distintas escalas y orientaciones.
- Partición 70 / 20 / 10: 31 imágenes de train, 9 de validación y 4 de test.
- Augmentation (solo en train): resize a 640×640, flip horizontal y vertical, rotación y variación de brillo. El conjunto final de entrenamiento queda en 75 imágenes y 89 instancias.

## Experimento

Se entrenaron dos configuraciones con 100 épocas e `imgsz=640`, variando **solo el tamaño del modelo** para que la comparación sea limpia:

| Configuración | Parámetros | Precision | Recall | mAP@50 | mAP@50-95 |
|---|:---:|:---:|:---:|:---:|:---:|
| A: `yolo11n` (nano) | 2.6 M | 0.794 | 0.889 | **0.871** | **0.504** |
| B: `yolo11s` (small) | 9.4 M | 0.852 | 0.644 | 0.722 | 0.465 |

*Métricas sobre el conjunto de validación (9 imágenes), con los mejores pesos de cada corrida.*

![Curvas de entrenamiento: configuración A (arriba) y B (abajo)](docs/03_curvas_entrenamiento.png)

**El modelo más chico ganó.** `yolo11s` tiene unas 3,6 veces más parámetros para ajustar con los mismos pocos ejemplos, y se nota: validación inestable y 13 falsos positivos contra 7 aciertos en su matriz de confusión. Con este dataset el cuello de botella son los datos, no la arquitectura.

![Matrices de confusión: A (izquierda) y B (derecha)](docs/04_matrices_confusion.png)

## Resultado final (modelo `yolo11n`, conjunto de test)

| Precision | Recall | mAP@50 | mAP@50-95 |
|:---:|:---:|:---:|:---:|
| 0.968 | 0.750 | 0.746 | 0.489 |

## Qué pasa con imágenes reales ("in the wild")

Se probó con fotos que no están en el dataset ni en test:

![Imágenes in the wild](docs/05_in_the_wild.jpg)

- **Funciona bien** con joysticks claros y fondos simples: confianzas de 0.91 a 0.95.
- **Falsos positivos** con objetos de formas parecidas, como una pantalla de TV antigua o un mueble.
- **Falla** con fondos saturados u oclusión: baja confianza y caja deformada en el peor caso.

La brecha entre "escena controlada" y "escena real" es la esperable con tan pocas imágenes de entrenamiento.

## Limitaciones

- **Dataset muy chico:** el test tiene 4 imágenes, así que una sola detección cambia mucho las métricas. Los números sirven para comparar configuraciones, no como garantía de rendimiento.
- La elección del modelo se hizo sobre validación (9 imágenes) y el test se usó una sola vez, pero ambos conjuntos son pequeños.
- Una sola clase y un tipo de escena dominante: el objeto es grande y ocupa en promedio cerca del 42 % de la imagen.

## Próximos pasos

- Ampliar el dataset, sobre todo con escenas saturadas, oclusión y objetos "confundibles".
- Augmentation dirigido a los errores: oclusión simulada y composiciones con objetos distractores.
- Separar la clase en PlayStation y Xbox.
- Probar `yolo11s` con más regularización o más épocas.

## Cómo ejecutarlo

1. Abrí el notebook en Colab con el botón de arriba y elegí un entorno con **GPU**.
2. Ejecutá las celdas en orden. El dataset se descarga solo desde la sección Releases de este repositorio (v1.0), y las imágenes "in the wild" desde una carpeta pública de Drive. No hace falta ninguna cuenta ni credencial.

## Stack

Python · Ultralytics YOLO11 · Roboflow · supervision · pandas · matplotlib · Google Colab
