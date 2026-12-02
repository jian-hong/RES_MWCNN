#!/usr/bin/env python
"""
visualize_snr_levels.py - Visualization of PD signals at different SNR levels.

Creates a visualization showing partial discharge signals degrading
from 15 dB to -15 dB SNR at 5 dB intervals.

SNR Levels: 15, 10, 5, 0, -5, -10, -15 dB (7 levels)
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap
from datetime import datetime

# Set style for publication-quality figures
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'axes.grid': True,
    'grid.alpha': 0.3,
})

# Constants
DEFAULT_FS = 1000e6  # 1 GHz sampling rate
DEFAULT_DURATION = 2e-6  # 2 microseconds
SAVE_DIR = Path("outputs")
SAVE_DIR.mkdir(exist_ok=True)

# SNR levels to visualize
SNR_LEVELS = [15, 10, 5, 0, -5, -10, -15]  # dB


# =============================================================================
# SIGNAL GENERATION
# =============================================================================

def generate_damped_oscillatory_pulse(t, A=1.0, tau1=1e-6, tau2=0.1e-6, fc=20e6, t0=0):
    """Generate a double-exponential damped oscillatory pulse."""
    t_shifted = t - t0
    t_shifted = np.maximum(t_shifted, 0)
    
    envelope = A * (np.exp(-t_shifted / tau1) - np.exp(-t_shifted / tau2))
    oscillation = np.sin(2 * np.pi * fc * t_shifted)
    pulse = envelope * oscillation
    pulse[t < t0] = 0
    
    return pulse


def generate_pd_signal(t, pd_type='corona', num_pulses=3, seed=42):
    """
    Generate a PD signal of specified type.
    
    Args:
        t: Time vector
        pd_type: 'corona', 'internal', or 'surface'
        num_pulses: Number of discharge pulses
        seed: Random seed for reproducibility
    
    Returns:
        signal: Generated PD signal (normalized)
    """
    rng = np.random.default_rng(seed)
    signal = np.zeros_like(t)
    
    # Parameters based on PD type
    if pd_type == 'corona':
        tau1_range = (0.3e-6, 0.6e-6)
        tau2_range = (0.02e-6, 0.04e-6)
        fc_range = (25e6, 40e6)
    elif pd_type == 'internal':
        tau1_range = (1.2e-6, 2.0e-6)
        tau2_range = (0.1e-6, 0.2e-6)
        fc_range = (10e6, 18e6)
    else:  # surface
        tau1_range = (0.6e-6, 1.0e-6)
        tau2_range = (0.05e-6, 0.1e-6)
        fc_range = (18e6, 28e6)
    
    for i in range(num_pulses):
        tau1 = rng.uniform(*tau1_range)
        tau2 = rng.uniform(*tau2_range)
        fc = rng.uniform(*fc_range)
        A = rng.uniform(0.6, 1.0)
        t_start = rng.uniform(0.15e-6, 1.5e-6)
        
        pulse = generate_damped_oscillatory_pulse(t, A, tau1, tau2, fc, t_start)
        signal += pulse
    
    # Normalize
    if np.max(np.abs(signal)) > 0:
        signal = signal / np.max(np.abs(signal))
    
    return signal


def add_noise_at_snr(signal, snr_db):
    """
    Add white Gaussian noise to achieve target SNR.
    
    Args:
        signal: Clean input signal
        snr_db: Target SNR in dB
    
    Returns:
        noisy_signal: Signal with added noise
        noise: The noise component
    """
    signal_power = np.mean(signal ** 2)
    if signal_power < 1e-10:
        signal_power = 1.0
    
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.random.randn(len(signal)) * np.sqrt(noise_power)
    
    return signal + noise, noise


def calculate_actual_snr(clean, noisy):
    """Calculate actual SNR between clean and noisy signals."""
    noise = noisy - clean
    signal_power = np.mean(clean ** 2)
    noise_power = np.mean(noise ** 2)
    
    if noise_power < 1e-10:
        return float('inf')
    
    snr = 10 * np.log10(signal_power / noise_power)
    return snr


# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================

def create_snr_visualization_single_type(pd_type='corona'):
    """
    Create visualization showing PD signal at different SNR levels.
    
    Args:
        pd_type: Type of PD signal ('corona', 'internal', 'surface')
    """
    # Time vector
    num_samples = 2001
    t = np.linspace(0, DEFAULT_DURATION, num_samples)
    t_us = t * 1e6
    
    # Generate clean PD signal
    np.random.seed(42)
    clean_signal = generate_pd_signal(t, pd_type=pd_type, num_pulses=3, seed=42)
    
    # Color gradient from green (high SNR) to red (low SNR)
    colors = plt.cm.RdYlGn(np.linspace(0.85, 0.15, len(SNR_LEVELS)))
    
    # Create figure
    fig = plt.figure(figsize=(16, 14))
    gs = GridSpec(len(SNR_LEVELS) + 1, 2, figure=fig, width_ratios=[3, 1],
                  hspace=0.3, wspace=0.15)
    
    type_names = {'corona': 'Corona', 'internal': 'Internal', 'surface': 'Surface'}
    fig.suptitle(f'{type_names[pd_type]} Partial Discharge at Different SNR Levels\n(15 dB to -15 dB)', 
                 fontsize=16, fontweight='bold', y=0.98, color='#1D3557')
    
    # Row 0: Clean signal reference
    ax_clean = fig.add_subplot(gs[0, 0])
    ax_clean.plot(t_us, clean_signal, color='#1D3557', linewidth=1.5)
    ax_clean.fill_between(t_us, clean_signal, alpha=0.3, color='#1D3557')
    ax_clean.set_ylabel('Amplitude')
    ax_clean.set_title('Clean Reference Signal (No Noise)', fontweight='bold', color='#1D3557')
    ax_clean.set_xlim([0, 2.0])
    ax_clean.set_ylim([-1.5, 1.5])
    
    # Info box for clean signal
    ax_clean_info = fig.add_subplot(gs[0, 1])
    ax_clean_info.axis('off')
    clean_info = (
        f"CLEAN {type_names[pd_type].upper()}\n"
        "────────────────\n"
        "SNR: ∞ (No noise)\n\n"
        "This is the ground\n"
        "truth signal that\n"
        "denoising algorithms\n"
        "aim to recover."
    )
    ax_clean_info.text(0.1, 0.9, clean_info, transform=ax_clean_info.transAxes,
                       fontsize=10, verticalalignment='top', fontfamily='monospace',
                       bbox=dict(boxstyle='round,pad=0.5', facecolor='#1D3557', 
                                alpha=0.1, edgecolor='#1D3557'))
    
    # Rows 1-7: Different SNR levels
    for idx, snr in enumerate(SNR_LEVELS):
        np.random.seed(100 + idx)  # Different noise for each SNR
        noisy_signal, noise = add_noise_at_snr(clean_signal, snr)
        actual_snr = calculate_actual_snr(clean_signal, noisy_signal)
        
        color = colors[idx]
        
        # Signal plot
        ax_signal = fig.add_subplot(gs[idx + 1, 0])
        ax_signal.plot(t_us, noisy_signal, color=color, linewidth=0.6, alpha=0.9)
        ax_signal.plot(t_us, clean_signal, color='#1D3557', linewidth=1.0, alpha=0.4,
                       linestyle='--', label='Clean reference')
        ax_signal.set_ylabel('Amplitude')
        ax_signal.set_xlim([0, 2.0])
        
        # Adjust y-limits based on noise level
        y_max = max(1.5, np.abs(noisy_signal).max() * 1.1)
        ax_signal.set_ylim([-y_max, y_max])
        
        if idx == len(SNR_LEVELS) - 1:
            ax_signal.set_xlabel('Time (μs)')
        
        # SNR label with color coding
        snr_label = f'SNR = {snr:+d} dB'
        quality = 'Excellent' if snr >= 10 else 'Good' if snr >= 5 else 'Moderate' if snr >= 0 else 'Poor' if snr >= -5 else 'Very Poor' if snr >= -10 else 'Extreme'
        
        ax_signal.text(0.02, 0.95, snr_label, transform=ax_signal.transAxes,
                       fontsize=11, fontweight='bold', va='top', ha='left',
                       color='white',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor=color, 
                                alpha=0.9, edgecolor='none'))
        
        # Info panel
        ax_info = fig.add_subplot(gs[idx + 1, 1])
        ax_info.axis('off')
        
        noise_power = np.mean(noise ** 2)
        signal_power = np.mean(clean_signal ** 2)
        
        info_text = (
            f"SNR: {snr:+d} dB\n"
            f"────────────────\n"
            f"Quality: {quality}\n\n"
            f"Signal Power: {signal_power:.4f}\n"
            f"Noise Power: {noise_power:.4f}\n"
            f"Actual SNR: {actual_snr:.1f} dB\n\n"
        )
        
        if snr >= 10:
            info_text += "PD clearly visible\nMinimal denoising needed"
        elif snr >= 5:
            info_text += "PD visible\nLight denoising helps"
        elif snr >= 0:
            info_text += "PD partially obscured\nDenoising recommended"
        elif snr >= -5:
            info_text += "PD heavily corrupted\nStrong denoising needed"
        elif snr >= -10:
            info_text += "PD barely detectable\nAdvanced methods required"
        else:
            info_text += "PD buried in noise\nExtreme challenge for\ndenoising algorithms"
        
        ax_info.text(0.1, 0.95, info_text, transform=ax_info.transAxes,
                     fontsize=9, verticalalignment='top', fontfamily='monospace',
                     bbox=dict(boxstyle='round,pad=0.4', facecolor=color, 
                              alpha=0.15, edgecolor=color))
    
    # Add timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    fig.text(0.99, 0.01, f'Generated: {timestamp} | {type_names[pd_type]} PD @ 1 GHz',
             fontsize=8, ha='right', va='bottom', alpha=0.5)
    
    # Save
    save_path = SAVE_DIR / f'pd_{pd_type}_snr_levels.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()
    
    print(f"Saved: {save_path}")
    return save_path


def create_snr_comparison_all_types():
    """
    Create a comparison visualization showing all three PD types at selected SNR levels.
    """
    # Time vector
    num_samples = 2001
    t = np.linspace(0, DEFAULT_DURATION, num_samples)
    t_us = t * 1e6
    
    # Generate clean signals for each type
    corona = generate_pd_signal(t, pd_type='corona', num_pulses=3, seed=42)
    internal = generate_pd_signal(t, pd_type='internal', num_pulses=2, seed=43)
    surface = generate_pd_signal(t, pd_type='surface', num_pulses=3, seed=44)
    
    signals = {
        'Corona': (corona, '#E63946'),
        'Internal': (internal, '#457B9D'),
        'Surface': (surface, '#2A9D8F')
    }
    
    # Selected SNR levels for comparison
    selected_snr = [15, 5, -5, -15]
    
    fig, axes = plt.subplots(len(selected_snr), 3, figsize=(16, 12), sharex=True)
    fig.suptitle('Three PD Types at Different SNR Levels', 
                 fontsize=16, fontweight='bold', y=0.98, color='#1D3557')
    
    for row_idx, snr in enumerate(selected_snr):
        for col_idx, (name, (clean_sig, color)) in enumerate(signals.items()):
            ax = axes[row_idx, col_idx]
            
            np.random.seed(200 + row_idx * 10 + col_idx)
            noisy_sig, _ = add_noise_at_snr(clean_sig, snr)
            
            ax.plot(t_us, noisy_sig, color=color, linewidth=0.6, alpha=0.85)
            ax.plot(t_us, clean_sig, color='#1D3557', linewidth=0.8, alpha=0.3,
                    linestyle='--')
            
            ax.set_xlim([0, 2.0])
            y_max = max(1.5, np.abs(noisy_sig).max() * 1.1)
            ax.set_ylim([-y_max, y_max])
            ax.grid(True, alpha=0.3)
            
            if row_idx == 0:
                ax.set_title(name, fontweight='bold', color=color, fontsize=12)
            
            if col_idx == 0:
                ax.set_ylabel(f'SNR={snr:+d}dB\nAmplitude', fontsize=10)
            
            if row_idx == len(selected_snr) - 1:
                ax.set_xlabel('Time (μs)')
    
    plt.tight_layout()
    
    save_path = SAVE_DIR / 'pd_all_types_snr_comparison.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"Saved: {save_path}")
    return save_path


def create_snr_degradation_overview():
    """
    Create an overview figure showing SNR degradation in a compact format.
    """
    # Time vector
    num_samples = 2001
    t = np.linspace(0, DEFAULT_DURATION, num_samples)
    t_us = t * 1e6
    
    # Generate clean signal (using corona as example)
    clean_signal = generate_pd_signal(t, pd_type='corona', num_pulses=3, seed=42)
    
    # Create colormap from green to red
    colors = plt.cm.RdYlGn(np.linspace(0.9, 0.1, len(SNR_LEVELS)))
    
    fig, axes = plt.subplots(1, len(SNR_LEVELS), figsize=(18, 4), sharey=True)
    fig.suptitle('PD Signal Degradation: 15 dB → -15 dB SNR', 
                 fontsize=14, fontweight='bold', y=1.02, color='#1D3557')
    
    for idx, (ax, snr) in enumerate(zip(axes, SNR_LEVELS)):
        np.random.seed(300 + idx)
        noisy_signal, _ = add_noise_at_snr(clean_signal, snr)
        
        ax.plot(t_us, noisy_signal, color=colors[idx], linewidth=0.5, alpha=0.9)
        ax.set_xlim([0, 2.0])
        ax.set_ylim([-2.5, 2.5])
        ax.set_xlabel('Time (μs)', fontsize=9)
        
        # SNR label at top
        ax.set_title(f'{snr:+d} dB', fontweight='bold', color=colors[idx], fontsize=12,
                     bbox=dict(boxstyle='round,pad=0.3', facecolor=colors[idx], 
                              alpha=0.2, edgecolor='none'))
        
        if idx == 0:
            ax.set_ylabel('Amplitude')
        
        ax.grid(True, alpha=0.3)
    
    # Add arrow indicating degradation
    fig.text(0.5, -0.02, '← Better Quality                    Signal Degradation                    Worse Quality →',
             fontsize=11, ha='center', va='top', style='italic', color='#666666')
    
    plt.tight_layout()
    
    save_path = SAVE_DIR / 'pd_snr_degradation_overview.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"Saved: {save_path}")
    return save_path


def main():
    """Generate all SNR level visualizations."""
    print("=" * 70)
    print("PD Signal SNR Level Visualization Generator")
    print("=" * 70)
    print(f"Output directory: {SAVE_DIR.absolute()}")
    print(f"SNR Levels: {SNR_LEVELS} dB")
    print()
    
    print("Generating visualizations...")
    print()
    
    # Main visualization for corona (most common)
    print("1. Creating Corona PD SNR levels visualization...")
    path1 = create_snr_visualization_single_type('corona')
    
    # Internal PD
    print("2. Creating Internal PD SNR levels visualization...")
    path2 = create_snr_visualization_single_type('internal')
    
    # Surface PD
    print("3. Creating Surface PD SNR levels visualization...")
    path3 = create_snr_visualization_single_type('surface')
    
    # Comparison of all types
    print("4. Creating all types comparison...")
    path4 = create_snr_comparison_all_types()
    
    # Overview/summary figure
    print("5. Creating SNR degradation overview...")
    path5 = create_snr_degradation_overview()
    
    print()
    print("=" * 70)
    print("VISUALIZATION COMPLETE!")
    print("=" * 70)
    print()
    print("Generated files:")
    print(f"  1. {path1}")
    print(f"  2. {path2}")
    print(f"  3. {path3}")
    print(f"  4. {path4}")
    print(f"  5. {path5}")
    print()
    print("SNR Level Guide:")
    print("  +15 dB : Excellent - PD clearly visible")
    print("  +10 dB : Good - Minimal noise")
    print("   +5 dB : Moderate - Light noise")
    print("    0 dB : Fair - Signal = Noise power")
    print("   -5 dB : Poor - Heavy noise")
    print("  -10 dB : Very Poor - PD barely visible")
    print("  -15 dB : Extreme - PD buried in noise")


if __name__ == '__main__':
    main()
