# Sea Turtle Fusion Classification (RGB + Sobel + Histogram)
[Parkpoom Chaisiriprasert](https://scholar.google.com/citations?user=i1xYr4EAAAAJ&hl=en), [Apicha Deearom](https://scholar.google.com/citations?user=8apYIFsAAAAJ&hl=en)

A multi-input deep learning framework for **fine-grained sea turtle species classification** under challenging underwater conditions.  
This project fuses **appearance** and **structural cues** to improve robustness against occlusion, low illumination, and noisy backgrounds.

---

## Overview

This repository provides code for a multi-input classification pipeline that integrates:

- **RGB appearance** (semantic/color information)
- **Sobel edge maps** (morphological/structural cues)
- **Grayscale histogram (256 bins)** (global intensity distribution)

The framework is built on **ResNet-50** and supports multiple fusion strategies via lightweight modules.

---

## Abstract

Accurate classification of sea turtle species is crucial for ecological monitoring and conservation, yet traditional visual classification methods remain limited by underwater imaging challenges such as occlusions, poor lighting, and background noise. To address these limitations, we propose an enhanced deep learning-based classification framework that integrates both color and structural features to improve the robustness of species recognition in complex marine environments. Building upon the ResNet-50 backbone, we introduce a four-channel input tensor comprising RGB data and Sobel-filtered edge maps, capturing both semantic and morphological information. Two novel fusion modules, LiteAFNet and AlphaBlendNet, are designed to integrate these features effectively. LiteAFNet leverages a lightweight attention mechanism to highlight discriminative regions, while AlphaBlendNet adaptively balances RGB and edge cues based on spatial context. Experimental results demonstrate significant improvements in classification performance across all evaluation metrics. Specifically, AlphaBlendNet achieves the highest precision (0.84), recall (0.88), F1-score (0.86), and mean average precision (mAP) of 87.2%, outperforming both the baseline fusion and LiteAFNet configurations. These results indicate that integrating color histograms with structural edge features enhances the model’s ability to distinguish between species with similar visual traits. This framework offers a scalable, accurate, and automated solution for underwater species classification and holds potential for broader application in marine biodiversity monitoring.

---

## Fusion Options

| Option (`fusion_type`) | Module | Description |
|---|---|---|
| `none` | Baseline | Identity (no additional fusion) |
| `light` | **LiteAFNet** | Lightweight attention to highlight discriminative regions |
| `dynamic` | **AlphaBlendNet** | Adaptive blending of RGB and edge cues via learnable alpha |

**Output classes (7):** Flatback, Green, Hawksbill, Kemp’s Ridley, Leatherback, Loggerhead, Olive Ridley

---

## Dependencies

- `torch`
- `torchvision`
- `opencv-python`
- `numpy`
- `Pillow`

---
