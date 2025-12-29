# Data Usage Analysis: Q.Lin vs TGAN

## Overview

This document analyzes the data sources used for training the MR-TAE-Fusion model.

---

## Q.Lin Dataset (Real PD Signals)

### Source Files
| File | Size | Particle Diameter | Amplitude Factor |
|------|------|-------------------|------------------|
| `data1.0mm.mat` | 211 MB | 1.0mm (Small) | 0.6 |
| `data1.8mm.mat` | 378 MB | 1.8mm (Medium) | 0.8 |
| `data2.0mm.mat` | 462 MB | 2.0mm (Standard) | 1.0 |
| `data2.5mm.mat` | 468 MB | 2.5mm (Large) | 1.2 |
| **Total** | **~1.52 GB** | - | - |

### Data Splitting
- **Training Set**: 70% of each diameter category
- **Validation Set**: 30% of each diameter category

### Estimated Signal Counts
Based on signal length of 2001 samples per segment:
- **1.0mm**: ~105,000 segments (211MB / ~2KB per segment)
- **1.8mm**: ~189,000 segments
- **2.0mm**: ~231,000 segments
- **2.5mm**: ~234,000 segments
- **Total Available**: ~759,000 segments

### Usage in Training (200K samples, balanced)
| Class | Q.Lin Data | Synthetic Data | Total |
|-------|------------|----------------|-------|
| Class 0 (Background) | 0 | 40,000 | 40,000 |
| Class 1 (Corona) | 0 | 40,000 | 40,000 |
| **Class 2 (Surface)** | **28,000** | 12,000 | 40,000 |
| Class 3 (Internal) | 0 | 40,000 | 40,000 |
| Class 4 (Treeing) | 0 | 40,000 | 40,000 |
| **Total** | **28,000 (14%)** | 172,000 (86%) | 200,000 |

---

## TGAN (Synthetic Noise Generation)

### Purpose
TGAN (Time-series Generative Adversarial Network) generates realistic noise patterns learned from the Q.Lin dataset's quiet regions.

### Architecture
```
Generator (NoiseGenerator):
- Input: Random noise vector (100 dimensions)
- Output: Realistic noise signal (2001 samples)
- Uses transposed convolutions for upsampling

Discriminator (NoiseDiscriminator):
- Input: Noise signal (2001 samples)
- Output: Critic score (real vs fake)
- Uses strided convolutions for downsampling
- WGAN-GP for stable training
```

### Training Data Source
Noise segments extracted from Q.Lin data:
- **Extraction Criteria**: Regions where |amplitude| < 0.2 × max(|signal|)
- **Minimum Length**: 500 samples
- **Source**: All diameter categories

### Usage in Comprehensive Training
- **Phase 6 (Extreme)**: SNR -25dB to -15dB
- **Blended with disruptive noise**: Impulses + baseline drift
- **Purpose**: Robustness to real-world noise conditions

---

## Data Flow Summary

```
┌─────────────────────────────────────────────────────────────────┐
│                    DATA SOURCES                                  │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────────────┐    ┌──────────────────────┐           │
│  │   Q.Lin Real Data    │    │   Synthetic Signals  │           │
│  │  (1.0-2.5mm metal)   │    │   (Types A-G)        │           │
│  │  ~1.52 GB, ~759K     │    │   Pulse generators   │           │
│  │  segments            │    │                      │           │
│  └──────────┬───────────┘    └──────────┬───────────┘           │
│             │                           │                        │
│             ▼                           ▼                        │
│  ┌──────────────────────┐    ┌──────────────────────┐           │
│  │  70% Train / 30% Val │    │  Generated on-the-fly│           │
│  └──────────┬───────────┘    └──────────┬───────────┘           │
│             │                           │                        │
│             ▼                           ▼                        │
│  ┌──────────────────────────────────────────────────┐           │
│  │              ComprehensiveDataset                 │           │
│  │  ├── Class 0 (BG):      100% Synthetic            │           │
│  │  ├── Class 1 (Corona):  100% Synthetic            │           │
│  │  ├── Class 2 (Surface): 70% Q.Lin + 30% Synthetic │           │
│  │  ├── Class 3 (Internal):100% Synthetic            │           │
│  │  └── Class 4 (Treeing): 100% Synthetic            │           │
│  └──────────────────────────────────────────────────┘           │
│                                                                  │
│  ┌──────────────────────────────────────────────────┐           │
│  │                    TGAN Noise                     │           │
│  │  ├── Trained on Q.Lin quiet regions               │           │
│  │  └── Used in Phase 6 (Extreme noise)              │           │
│  └──────────────────────────────────────────────────┘           │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Key Statistics

| Metric | Value |
|--------|-------|
| Total Q.Lin data size | ~1.52 GB |
| Estimated Q.Lin segments | ~759,000 |
| Q.Lin segments used per 200K run | ~28,000 (3.7% of available) |
| Q.Lin ratio in training | 14% of total samples |
| Synthetic data ratio | 86% of total samples |
| TGAN noise dimension | 100 |
| TGAN output length | 2001 samples |

---

## Recommendations

1. **Increase Q.Lin Usage**: Consider using more Q.Lin real data for better generalization
2. **Data Augmentation**: Apply time-shift, amplitude scaling to Q.Lin data
3. **Cross-Diameter Training**: Ensure balanced sampling across all metal particle sizes
4. **TGAN Training**: Train TGAN on more diverse noise samples for better generalization
