#!/usr/bin/env python
"""
visualize_corona_noise.py - Zoomed-in Corona discharge with various noise types.

Creates a 5-row visualization showing:
1. Corona + AWGN (Additive White Gaussian Noise)
2. Corona + Narrow Band Interference
3. Corona + Powerline Base Noise (50/60 Hz harmonics)
4. Corona + Stochastic Impulsive Noise
5. Corona + Combined Noise (all above)
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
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


def generate_corona_discharge(t, num_pulses=3, seed=42):
    """
    Generate Corona discharge signal.
    Corona: High frequency (25-40 MHz), fast damping
    """
    rng = np.random.default_rng(seed)
    signal = np.zeros_like(t)
    
    for i in range(num_pulses):
        tau1 = rng.uniform(0.3e-6, 0.5e-6)
        tau2 = rng.uniform(0.02e-6, 0.04e-6)
        fc = rng.uniform(28e6, 38e6)
        A = rng.uniform(0.7, 1.0)
        t_start = rng.uniform(0.2e-6, 1.4e-6)
        
        pulse = generate_damped_oscillatory_pulse(t, A, tau1, tau2, fc, t_start)
        signal += pulse
    
    if np.max(np.abs(signal)) > 0:
        signal = signal / np.max(np.abs(signal))
    
    return signal


# =============================================================================
# NOISE GENERATION FUNCTIONS
# =============================================================================

def add_awgn(signal, snr_db=-10):
    """
    Add Additive White Gaussian Noise (AWGN).
    
    AWGN is the most common noise model - flat spectrum across all frequencies.
    Sources: thermal noise in electronics, background radiation.
    """
    signal_power = np.mean(signal ** 2)
    if signal_power < 1e-10:
        signal_power = 1.0
    
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.random.randn(len(signal)) * np.sqrt(noise_power)
    
    return signal + noise, noise


def add_narrowband_interference(signal, t, fs, freq_center=15e6, bandwidth=2e6, amplitude=0.3):
    """
    Add Narrow Band Interference (NBI).
    
    NBI occurs from radio transmitters, communication systems, or 
    switching operations. Concentrated energy in narrow frequency band.
    """
    # Create narrowband noise using modulated carrier
    carrier = np.sin(2 * np.pi * freq_center * t)
    
    # Modulate with band-limited noise
    n_samples = len(t)
    noise_baseband = np.random.randn(n_samples)
    
    # Low-pass filter to create bandwidth-limited noise
    # Simple moving average as low-pass approximation
    filter_width = int(fs / bandwidth / 2)
    if filter_width > 1:
        kernel = np.ones(filter_width) / filter_width
        noise_baseband = np.convolve(noise_baseband, kernel, mode='same')
    
    # Normalize and modulate
    noise_baseband = noise_baseband / (np.max(np.abs(noise_baseband)) + 1e-10)
    nbi_noise = amplitude * noise_baseband * carrier
    
    return signal + nbi_noise, nbi_noise


def add_powerline_noise(signal, t, base_freq=50, num_harmonics=5, amplitude=0.25):
    """
    Add Powerline Base Noise (50/60 Hz harmonics).
    
    Powerline interference comes from AC mains coupling into measurement
    systems. Contains fundamental frequency plus harmonics.
    """
    noise = np.zeros_like(signal)
    
    for h in range(1, num_harmonics + 1):
        freq = base_freq * h
        # Harmonics typically decrease in amplitude
        harmonic_amp = amplitude / h
        phase = np.random.uniform(0, 2 * np.pi)
        noise += harmonic_amp * np.sin(2 * np.pi * freq * t + phase)
    
    return signal + noise, noise


def add_stochastic_impulsive_noise(signal, t, rate=5e6, amplitude_range=(0.3, 0.8), 
                                    pulse_width_range=(5e-9, 20e-9)):
    """
    Add Stochastic Impulsive Noise (SIN).
    
    Impulsive noise from switching transients, corona from other sources,
    or random electrical discharges. Characterized by sudden, short-duration
    spikes occurring at random times.
    """
    duration = t[-1] - t[0]
    fs = len(t) / duration
    dt = 1 / fs
    
    # Number of impulses (Poisson distributed)
    mean_impulses = int(rate * duration)
    num_impulses = np.random.poisson(mean_impulses)
    num_impulses = max(3, min(num_impulses, 15))  # Limit for visualization
    
    noise = np.zeros_like(signal)
    
    for _ in range(num_impulses):
        # Random impulse time
        t_impulse = np.random.uniform(t[0], t[-1])
        
        # Random amplitude (can be positive or negative)
        amp = np.random.uniform(*amplitude_range)
        if np.random.rand() > 0.5:
            amp = -amp
        
        # Random pulse width
        width = np.random.uniform(*pulse_width_range)
        
        # Create impulse (Gaussian-shaped for smooth rendering)
        impulse = amp * np.exp(-((t - t_impulse) ** 2) / (2 * (width/3) ** 2))
        noise += impulse
    
    return signal + noise, noise


def add_combined_noise(signal, t, fs, snr_db=-10):
    """
    Add all noise types combined.
    
    Real-world PD measurements typically contain multiple noise sources
    superimposed on the signal.
    """
    # Scale factors to balance noise contributions
    awgn_scale = 0.4
    nbi_scale = 0.2
    powerline_scale = 0.15
    impulsive_scale = 0.25
    
    # Generate individual noise components
    _, awgn_noise = add_awgn(np.zeros_like(signal), snr_db)
    _, nbi_noise = add_narrowband_interference(np.zeros_like(signal), t, fs)
    _, pl_noise = add_powerline_noise(np.zeros_like(signal), t)
    _, imp_noise = add_stochastic_impulsive_noise(np.zeros_like(signal), t)
    
    # Combine with scaling
    combined_noise = (awgn_scale * awgn_noise + 
                      nbi_scale * nbi_noise + 
                      powerline_scale * pl_noise + 
                      impulsive_scale * imp_noise)
    
    # Scale combined noise to achieve target SNR
    signal_power = np.mean(signal ** 2)
    if signal_power > 1e-10:
        target_noise_power = signal_power / (10 ** (snr_db / 10))
        current_noise_power = np.mean(combined_noise ** 2)
        if current_noise_power > 1e-10:
            scale = np.sqrt(target_noise_power / current_noise_power)
            combined_noise = combined_noise * scale
    
    return signal + combined_noise, combined_noise


# =============================================================================
# VISUALIZATION
# =============================================================================

def create_corona_noise_visualization():
    """
    Create 5-row visualization of corona discharge with different noise types.
    """
    # Time vector
    num_samples = 2001
    t = np.linspace(0, DEFAULT_DURATION, num_samples)
    t_us = t * 1e6  # Microseconds for plotting
    
    # Generate clean corona signal
    clean_corona = generate_corona_discharge(t, num_pulses=3, seed=42)
    
    # Generate noisy versions
    np.random.seed(123)  # Reproducibility
    
    corona_awgn, noise_awgn = add_awgn(clean_corona, snr_db=-8)
    corona_nbi, noise_nbi = add_narrowband_interference(clean_corona, t, DEFAULT_FS, 
                                                         freq_center=12e6, amplitude=0.35)
    corona_powerline, noise_powerline = add_powerline_noise(clean_corona, t, 
                                                             base_freq=50, amplitude=0.3)
    corona_impulsive, noise_impulsive = add_stochastic_impulsive_noise(clean_corona, t,
                                                                        rate=8e6, amplitude_range=(0.4, 0.9))
    corona_combined, noise_combined = add_combined_noise(clean_corona, t, DEFAULT_FS, snr_db=-8)
    
    # Color scheme
    colors = {
        'clean': '#1D3557',       # Dark blue for clean signal
        'awgn': '#E63946',        # Red
        'nbi': '#F4A261',         # Orange
        'powerline': '#2A9D8F',   # Teal
        'impulsive': '#9B59B6',   # Purple
        'combined': '#E74C3C',    # Bright red
        'noise': '#95A5A6'        # Gray for noise
    }
    
    # Create figure
    fig = plt.figure(figsize=(16, 14))
    gs = GridSpec(5, 3, figure=fig, width_ratios=[2.5, 2.5, 1], 
                  hspace=0.35, wspace=0.25)
    
    fig.suptitle('Corona Discharge Signal with Various Noise Types\n(Zoomed View)', 
                 fontsize=16, fontweight='bold', y=0.98, color='#1D3557')
    
    # Data for each row
    rows_data = [
        {
            'name': 'AWGN (Additive White Gaussian Noise)',
            'noisy': corona_awgn,
            'noise': noise_awgn,
            'color': colors['awgn'],
            'description': (
                "AWGN\n"
                "────────────────────\n"
                "• Flat spectrum (white)\n"
                "• Thermal noise in electronics\n"
                "• Background radiation\n"
                "• Constant power spectral density\n\n"
                "SNR: -8 dB"
            )
        },
        {
            'name': 'Narrow Band Interference (NBI)',
            'noisy': corona_nbi,
            'noise': noise_nbi,
            'color': colors['nbi'],
            'description': (
                "NARROW BAND INTERFERENCE\n"
                "────────────────────\n"
                "• Radio transmitters\n"
                "• Communication systems\n"
                "• Switching operations\n"
                "• Concentrated at ~12 MHz\n\n"
                "Amplitude: 0.35"
            )
        },
        {
            'name': 'Powerline Noise (50 Hz + Harmonics)',
            'noisy': corona_powerline,
            'noise': noise_powerline,
            'color': colors['powerline'],
            'description': (
                "POWERLINE NOISE\n"
                "────────────────────\n"
                "• AC mains coupling\n"
                "• 50/60 Hz fundamental\n"
                "• Multiple harmonics\n"
                "• Common in substations\n\n"
                "Base: 50 Hz, 5 harmonics"
            )
        },
        {
            'name': 'Stochastic Impulsive Noise',
            'noisy': corona_impulsive,
            'noise': noise_impulsive,
            'color': colors['impulsive'],
            'description': (
                "STOCHASTIC IMPULSIVE\n"
                "────────────────────\n"
                "• Switching transients\n"
                "• Corona from other sources\n"
                "• Random electrical spikes\n"
                "• Short duration, high amplitude\n\n"
                "Rate: ~8 MHz occurrence"
            )
        },
        {
            'name': 'Combined Noise (All Sources)',
            'noisy': corona_combined,
            'noise': noise_combined,
            'color': colors['combined'],
            'description': (
                "COMBINED NOISE\n"
                "────────────────────\n"
                "All noise types mixed:\n"
                "• 40% AWGN\n"
                "• 20% Narrowband\n"
                "• 15% Powerline\n"
                "• 25% Impulsive\n\n"
                "Effective SNR: -8 dB"
            )
        }
    ]
    
    for row_idx, row_data in enumerate(rows_data):
        # Column 1: Clean + Noisy signal overlay
        ax_signal = fig.add_subplot(gs[row_idx, 0])
        ax_signal.plot(t_us, clean_corona, color=colors['clean'], linewidth=1.5, 
                       alpha=0.9, label='Clean Corona')
        ax_signal.plot(t_us, row_data['noisy'], color=row_data['color'], linewidth=0.8, 
                       alpha=0.7, label='With Noise')
        ax_signal.set_ylabel('Amplitude')
        ax_signal.set_ylim([-2.0, 2.0])
        ax_signal.set_xlim([0, 2.0])
        
        if row_idx == 0:
            ax_signal.set_title('Signal (Clean vs Noisy)', fontweight='bold')
            ax_signal.legend(loc='upper right', fontsize=8)
        if row_idx == 4:
            ax_signal.set_xlabel('Time (μs)')
        
        # Row label on y-axis
        ax_signal.text(-0.15, 0.5, f'Row {row_idx + 1}', transform=ax_signal.transAxes,
                       fontsize=10, fontweight='bold', va='center', ha='right',
                       color=row_data['color'])
        
        # Column 2: Noise only
        ax_noise = fig.add_subplot(gs[row_idx, 1])
        ax_noise.plot(t_us, row_data['noise'], color=colors['noise'], linewidth=0.8, alpha=0.9)
        ax_noise.fill_between(t_us, row_data['noise'], alpha=0.3, color=row_data['color'])
        ax_noise.set_ylabel('Amplitude')
        
        # Scale y-axis based on noise amplitude
        noise_max = max(np.abs(row_data['noise']).max() * 1.2, 0.5)
        ax_noise.set_ylim([-noise_max, noise_max])
        ax_noise.set_xlim([0, 2.0])
        
        if row_idx == 0:
            ax_noise.set_title('Noise Component Only', fontweight='bold')
        if row_idx == 4:
            ax_noise.set_xlabel('Time (μs)')
        
        # Add noise type label
        ax_noise.text(0.02, 0.98, row_data['name'], transform=ax_noise.transAxes,
                      fontsize=9, fontweight='bold', va='top', ha='left',
                      color=row_data['color'],
                      bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                               alpha=0.8, edgecolor=row_data['color']))
        
        # Column 3: Description
        ax_info = fig.add_subplot(gs[row_idx, 2])
        ax_info.axis('off')
        ax_info.text(0.05, 0.95, row_data['description'], transform=ax_info.transAxes,
                     fontsize=9, verticalalignment='top', fontfamily='monospace',
                     bbox=dict(boxstyle='round,pad=0.5', facecolor=row_data['color'], 
                              alpha=0.1, edgecolor=row_data['color']))
    
    # Add timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    fig.text(0.99, 0.01, f'Generated: {timestamp} | Corona PD @ 1 GHz sampling',
             fontsize=8, ha='right', va='bottom', alpha=0.5)
    
    # Save
    save_path = SAVE_DIR / 'corona_discharge_noise_types.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()
    
    print(f"Saved: {save_path}")
    return save_path


def create_zoomed_comparison():
    """
    Create additional zoomed-in view focusing on a specific time window.
    """
    # Time vector - zoomed window
    num_samples = 2001
    t_full = np.linspace(0, DEFAULT_DURATION, num_samples)
    
    # Generate clean corona signal
    clean_corona = generate_corona_discharge(t_full, num_pulses=3, seed=42)
    
    # Find the main pulse region (around 0.4-1.2 μs typically)
    zoom_start = 0.3e-6
    zoom_end = 1.2e-6
    zoom_mask = (t_full >= zoom_start) & (t_full <= zoom_end)
    
    t_zoom = t_full[zoom_mask]
    t_zoom_us = t_zoom * 1e6
    clean_zoom = clean_corona[zoom_mask]
    
    # Generate noisy versions (using same random seeds)
    np.random.seed(123)
    
    _, noise_awgn = add_awgn(clean_corona, snr_db=-8)
    _, noise_nbi = add_narrowband_interference(clean_corona, t_full, DEFAULT_FS, 
                                                freq_center=12e6, amplitude=0.35)
    _, noise_powerline = add_powerline_noise(clean_corona, t_full, base_freq=50, amplitude=0.3)
    _, noise_impulsive = add_stochastic_impulsive_noise(clean_corona, t_full,
                                                         rate=8e6, amplitude_range=(0.4, 0.9))
    _, noise_combined = add_combined_noise(clean_corona, t_full, DEFAULT_FS, snr_db=-8)
    
    # Extract zoomed regions
    noisy_signals = [
        ('AWGN', clean_zoom + noise_awgn[zoom_mask], '#E63946'),
        ('Narrowband', clean_zoom + noise_nbi[zoom_mask], '#F4A261'),
        ('Powerline', clean_zoom + noise_powerline[zoom_mask], '#2A9D8F'),
        ('Impulsive', clean_zoom + noise_impulsive[zoom_mask], '#9B59B6'),
        ('Combined', clean_zoom + noise_combined[zoom_mask], '#E74C3C'),
    ]
    
    # Create figure
    fig, axes = plt.subplots(5, 1, figsize=(14, 12), sharex=True)
    fig.suptitle('Zoomed Corona Discharge (0.3-1.2 μs) with Different Noise Types', 
                 fontsize=14, fontweight='bold', y=0.98, color='#1D3557')
    
    for ax, (name, noisy_signal, color) in zip(axes, noisy_signals):
        # Plot clean signal
        ax.plot(t_zoom_us, clean_zoom, color='#1D3557', linewidth=2.0, 
                alpha=0.8, label='Clean Corona')
        # Plot noisy signal
        ax.plot(t_zoom_us, noisy_signal, color=color, linewidth=0.8, 
                alpha=0.6, label=f'+ {name}')
        
        ax.set_ylabel('Amplitude')
        ax.set_ylim([-2.0, 2.0])
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=0.3)
        
        # Add row label
        ax.text(0.01, 0.95, name, transform=ax.transAxes, fontsize=11, 
                fontweight='bold', va='top', color=color,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
    axes[-1].set_xlabel('Time (μs)')
    
    plt.tight_layout()
    
    save_path = SAVE_DIR / 'corona_discharge_noise_zoomed.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"Saved: {save_path}")
    return save_path


def main():
    """Generate all corona noise visualizations."""
    print("=" * 70)
    print("Corona Discharge Noise Visualization Generator")
    print("=" * 70)
    print(f"Output directory: {SAVE_DIR.absolute()}")
    print()
    
    print("Generating visualizations...")
    print()
    
    # Main 5-row visualization
    print("1. Creating main noise types visualization...")
    path1 = create_corona_noise_visualization()
    
    # Zoomed comparison
    print("2. Creating zoomed comparison view...")
    path2 = create_zoomed_comparison()
    
    print()
    print("=" * 70)
    print("VISUALIZATION COMPLETE!")
    print("=" * 70)
    print()
    print("Generated files:")
    print(f"  1. {path1}")
    print(f"  2. {path2}")
    print()
    print("Noise Types Included:")
    print("  Row 1: AWGN - Additive White Gaussian Noise (thermal, background)")
    print("  Row 2: NBI - Narrow Band Interference (radio, communications)")
    print("  Row 3: Powerline - 50 Hz + harmonics (AC mains coupling)")
    print("  Row 4: Impulsive - Stochastic spikes (switching, other PD)")
    print("  Row 5: Combined - All noise sources mixed together")


if __name__ == '__main__':
    main()
