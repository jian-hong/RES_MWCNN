# Training Differences: train_comprehensive.py vs train_improved.py

## Overview

This document details the key differences between the two main training scripts used for the MR-TAE-Fusion model development.

| Aspect | train_improved.py | train_comprehensive.py |
|--------|-------------------|------------------------|
| **Lines of Code** | 607 | 894 |
| **Purpose** | Initial improved training | Full production training |
| **Status** | Baseline approach | Advanced implementation |

---

## 1. Data Sources

### train_improved.py
- **Dataset**: `PDSignalDataset` (synthetic signals only)
- **Sample Types**: Synthetic Type A, B, C waveforms
- **Training Samples**: 8,000 (fixed)
- **Validation Samples**: 1,000 (fixed)
- **No real data integration**

### train_comprehensive.py
- **Dataset**: `ComprehensiveDataset` (hybrid real + synthetic)
- **Q.Lin Real Data Integration**: 70% of Surface discharge samples from real metal particle experiments
- **Data Files Used**:
  - `data1.0mm.mat` (~211 MB) - Small particles
  - `data1.8mm.mat` (~378 MB) - Medium particles  
  - `data2.0mm.mat` (~462 MB) - Standard particles
  - `data2.5mm.mat` (~468 MB) - Large particles
- **Training Samples**: 200,000 (configurable via `--samples`)
- **Validation Samples**: Up to 5,000 (10% of training, capped)

---

## 2. Data Distribution (train_comprehensive.py)

### Q.Lin Data Usage
For Surface discharge class (Class 2):
- **70% Q.Lin real data** (configurable via `--qlin_ratio`)
- **30% synthetic Type B signals**

### Total Sample Distribution (Balanced)
| Class | Name | Samples (200K) | Source |
|-------|------|----------------|--------|
| 0 | Background | 40,000 | Type A (background-heavy) |
| 1 | Corona | 40,000 | Type A pulses |
| 2 | Surface | 40,000 | 70% Q.Lin + 30% Type B |
| 3 | Internal | 40,000 | Types C, D, E, F rotation |
| 4 | Treeing | 40,000 | Type G |

### TGAN Integration
- **Purpose**: Generate realistic noise for extreme conditions (Phase 6)
- **Training Data**: Noise segments extracted from Q.Lin quiet regions
- **Application**: SNR range -25dB to -15dB in final training phase

---

## 3. Number of Classes

| Script | Classes | Names |
|--------|---------|-------|
| train_improved.py | 4 | Background, Corona, Surface, Internal |
| train_comprehensive.py | **5** | Background, Corona, Surface, Internal, **Treeing** |

---

## 4. Curriculum Learning

### train_improved.py (5-Phase Simple Curriculum)
```
Phase 1 (0-20%):   SNR +5 to +10 dB  [Easy]
Phase 2 (20-40%):  SNR  0 to +5 dB   [Medium]
Phase 3 (40-60%):  SNR -5 to  0 dB   [Hard]
Phase 4 (60-80%):  SNR -10 to -5 dB  [Harder]
Phase 5 (80-100%): SNR -20 to -10 dB [Extreme]
```
- **Noise Types**: WGN → WGN+Impulsive → Composite

### train_comprehensive.py (6-Phase Revolutionary Curriculum)
```
Phase 1 (0-7%):    SNR +30 to +50 dB [Pure PD Shapes - Learn patterns]
Phase 2 (7-14%):   SNR -40 to -30 dB [Pure Noise - Learn what to ignore]
Phase 3 (14-30%):  SNR +5 to +15 dB  [PD + Light Noise]
Phase 4 (30-50%):  SNR -5 to +5 dB   [Mixed + Medium Noise]
Phase 5 (50-75%):  SNR -15 to -5 dB  [Temporal + Hard Noise]
Phase 6 (75-100%): SNR -25 to -15 dB [Extreme + TGAN Noise]
```
- **Key Difference**: Phases 1 & 2 teach the model to recognize PD patterns and noise separately before combining them
- **Disruptive Noise**: High-amplitude impulses + baseline drift added in Phases 2, 5, 6

---

## 5. Loss Functions

### train_improved.py
```python
ImprovedMultiTaskLoss:
├── Charbonnier Loss (α=1.0)
├── NCC Loss (α=0.5)          # Fixed weight
└── Focal-Dice Loss (α=0.3)   # Fixed weight
```

### train_comprehensive.py
```python
ConfigurableMultiTaskLoss:
├── Charbonnier Loss (α=1.0)
├── NCC Loss (α=0.8)          # Higher for better shape (configurable)
├── RMSE Loss (α=0.3)         # NEW: Added for amplitude accuracy
└── Focal-Dice Loss (α=0.3)   # Configurable via --alpha_seg
```
- **NaN Protection**: Added checks for zero variance and invalid values
- **Learnable Uncertainty**: Log-variance clamped to [-10, 10] for stability

---

## 6. Training Configuration

| Parameter | train_improved.py | train_comprehensive.py |
|-----------|-------------------|------------------------|
| Default Epochs | 150 | 700 |
| Batch Size | 24 | 32 |
| Learning Rate | 5e-4 | 3e-4 |
| Weight Decay | 1e-4 | 1e-4 |
| Gradient Clipping | 0.5 | 0.5 |
| Early Stopping | Yes (patience=20) | No |
| Validation Frequency | Every 5 epochs | Every 10 epochs |

### Scheduler
- **train_improved.py**: `OneCycleLR` with warm-up
- **train_comprehensive.py**: `CosineAnnealingWarmRestarts` (T_0=50, T_mult=2)

---

## 7. Additional Features in train_comprehensive.py

### Ground Truth Feedback
- **Frequency**: Every 50 epochs
- **Purpose**: Visual feedback showing failed predictions vs ground truth
- **Threshold**: Samples with NCC < 0.5 are flagged as failures

### Comparison vs Traditional Methods
- Built-in comparison table generator
- Reference wavelet (db4 soft threshold) baseline
- Metrics at multiple SNR levels (-5dB to -25dB)

### Output Organization
- **Timestamped run folders**: `outputs/run_YYYYMMDD_HHMMSS/`
- **Checkpoints**: Saved every 100 epochs
- **Visualizations**: Ground truth feedback saved every 50 epochs

---

## 8. Command Line Arguments (train_comprehensive.py only)

```bash
python train_comprehensive.py \
    --epochs 700 \
    --samples 200000 \
    --batch_size 32 \
    --lr 3e-4 \
    --alpha_ncc 0.8 \        # Tune for better NCC
    --alpha_seg 0.3 \        # Segmentation weight
    --alpha_rmse 0.3 \       # RMSE weight
    --qlin_ratio 0.7 \       # Q.Lin data ratio
    --seed 42 \
    --resume checkpoint.pth  # Resume training
```

---

## Summary

The `train_comprehensive.py` represents a significant evolution over `train_improved.py`:

1. **Real Data**: Integration of Q.Lin metal particle dataset
2. **More Classes**: 5 classes including Treeing
3. **Advanced Curriculum**: 6-phase learning with separate PD and noise phases
4. **TGAN Noise**: Synthetic realistic noise for extreme conditions
5. **Configurable Loss**: Tunable weights for NCC/RMSE optimization
6. **Robust Training**: NaN protection, ground truth feedback
7. **Scale**: 200K samples vs 8K, 700 epochs vs 150
