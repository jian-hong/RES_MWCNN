#!/usr/bin/env python
"""
visualize_pd_types.py - Visualization of three types of Partial Discharge signals.

Creates comprehensive visualizations showing:
1. Corona Discharge - high frequency, fast damping (e.g., sharp metallic protrusions)
2. Internal Discharge - lower frequency, slow damping (e.g., voids in insulation)
3. Surface Discharge - medium frequency characteristics (e.g., insulator surface defects)

Each discharge type has distinct physical characteristics that manifest in the signal
waveform morphology, frequency content, and damping behavior.
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.patches as mpatches
from datetime import datetime

# Set style for publication-quality figures
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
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
# SIGNAL GENERATION FUNCTIONS
# =============================================================================

def generate_damped_oscillatory_pulse(t, A=1.0, tau1=1e-6, tau2=0.1e-6, fc=20e6, t0=0):
    """
    Generate a double-exponential damped oscillatory pulse.
    
    This models the physical behavior of partial discharge pulses:
    - Double exponential envelope captures rise and decay dynamics
    - Oscillatory component represents the resonant frequency of the discharge
    
    Args:
        t: Time vector (seconds)
        A: Amplitude
        tau1: Decay time constant (controls how fast the pulse decays)
        tau2: Rise time constant (controls how fast the pulse rises)
        fc: Carrier/oscillation frequency (Hz)
        t0: Pulse start time offset
    
    Returns:
        Pulse waveform
    """
    t_shifted = t - t0
    t_shifted = np.maximum(t_shifted, 0)  # Zero before start time
    
    # Double exponential envelope
    envelope = A * (np.exp(-t_shifted / tau1) - np.exp(-t_shifted / tau2))
    
    # Oscillatory component
    oscillation = np.sin(2 * np.pi * fc * t_shifted)
    
    # Combined pulse
    pulse = envelope * oscillation
    
    # Zero out before start time
    pulse[t < t0] = 0
    
    return pulse


def generate_corona_discharge(t, num_pulses=3, seed=None):
    """
    Generate Corona discharge signal.
    
    Physical characteristics:
    - Occurs at sharp metallic protrusions or points in high voltage equipment
    - High electric field concentration at tips causes ionization
    - Fast rise time, high frequency oscillations (20-40 MHz typical)
    - Quick damping due to low energy discharge
    - Often periodic with AC cycle
    
    Args:
        t: Time vector
        num_pulses: Number of discharge pulses
        seed: Random seed for reproducibility
    
    Returns:
        signal: Corona discharge signal
        params: Dictionary of generation parameters
    """
    rng = np.random.default_rng(seed)
    
    signal = np.zeros_like(t)
    pulse_params = []
    
    for i in range(num_pulses):
        # Corona characteristics: high fc, fast decay
        tau1 = rng.uniform(0.3e-6, 0.6e-6)   # Fast decay
        tau2 = rng.uniform(0.02e-6, 0.04e-6)  # Very fast rise
        fc = rng.uniform(25e6, 40e6)          # High frequency
        A = rng.uniform(0.6, 1.0)
        
        # Distribute pulses across time window
        t_start = rng.uniform(0.1e-6, 1.6e-6)
        
        pulse = generate_damped_oscillatory_pulse(t, A, tau1, tau2, fc, t_start)
        signal += pulse
        
        pulse_params.append({
            'tau1': tau1, 'tau2': tau2, 'fc': fc, 'A': A, 't0': t_start
        })
    
    # Normalize
    if np.max(np.abs(signal)) > 0:
        signal = signal / np.max(np.abs(signal))
    
    return signal, {
        'type': 'Corona',
        'pulses': pulse_params,
        'characteristics': {
            'frequency_range': '25-40 MHz (high)',
            'damping': 'Fast (τ1: 0.3-0.6 μs)',
            'physical_source': 'Sharp protrusions, corona rings, conductor tips'
        }
    }


def generate_internal_discharge(t, num_pulses=2, seed=None):
    """
    Generate Internal discharge signal.
    
    Physical characteristics:
    - Occurs in voids/cavities within solid insulation
    - Gas in void breaks down under electric stress
    - Lower frequency oscillations (10-20 MHz typical)
    - Slower damping due to energy storage in cavity capacitance
    - Higher energy per discharge event
    
    Args:
        t: Time vector
        num_pulses: Number of discharge pulses
        seed: Random seed for reproducibility
    
    Returns:
        signal: Internal discharge signal
        params: Dictionary of generation parameters
    """
    rng = np.random.default_rng(seed)
    
    signal = np.zeros_like(t)
    pulse_params = []
    
    for i in range(num_pulses):
        # Internal PD characteristics: lower fc, slower decay
        tau1 = rng.uniform(1.2e-6, 2.0e-6)    # Slow decay
        tau2 = rng.uniform(0.1e-6, 0.2e-6)    # Moderate rise
        fc = rng.uniform(10e6, 18e6)          # Lower frequency
        A = rng.uniform(0.7, 1.0)
        
        # Distribute pulses
        t_start = rng.uniform(0.1e-6, 1.2e-6)
        
        pulse = generate_damped_oscillatory_pulse(t, A, tau1, tau2, fc, t_start)
        signal += pulse
        
        pulse_params.append({
            'tau1': tau1, 'tau2': tau2, 'fc': fc, 'A': A, 't0': t_start
        })
    
    # Normalize
    if np.max(np.abs(signal)) > 0:
        signal = signal / np.max(np.abs(signal))
    
    return signal, {
        'type': 'Internal',
        'pulses': pulse_params,
        'characteristics': {
            'frequency_range': '10-18 MHz (low)',
            'damping': 'Slow (τ1: 1.2-2.0 μs)',
            'physical_source': 'Voids, cavities, delamination in solid insulation'
        }
    }


def generate_surface_discharge(t, num_pulses=3, seed=None):
    """
    Generate Surface discharge signal.
    
    Physical characteristics:
    - Occurs along insulation surfaces (dielectric-air/gas interface)
    - Tracking phenomenon on contaminated or stressed surfaces
    - Medium frequency characteristics (15-30 MHz)
    - Intermediate damping behavior
    - Often occurs in clusters/bursts
    
    Args:
        t: Time vector
        num_pulses: Number of discharge pulses
        seed: Random seed for reproducibility
    
    Returns:
        signal: Surface discharge signal
        params: Dictionary of generation parameters
    """
    rng = np.random.default_rng(seed)
    
    signal = np.zeros_like(t)
    pulse_params = []
    
    for i in range(num_pulses):
        # Surface PD characteristics: medium parameters
        tau1 = rng.uniform(0.6e-6, 1.0e-6)    # Medium decay
        tau2 = rng.uniform(0.05e-6, 0.1e-6)   # Medium rise
        fc = rng.uniform(18e6, 28e6)          # Medium frequency
        A = rng.uniform(0.5, 1.0)
        
        # Surface discharges often cluster
        if i == 0:
            t_start = rng.uniform(0.2e-6, 0.6e-6)
        else:
            # Subsequent pulses cluster near the first
            t_start = pulse_params[0]['t0'] + rng.uniform(0.2e-6, 0.8e-6)
        
        pulse = generate_damped_oscillatory_pulse(t, A, tau1, tau2, fc, t_start)
        signal += pulse
        
        pulse_params.append({
            'tau1': tau1, 'tau2': tau2, 'fc': fc, 'A': A, 't0': t_start
        })
    
    # Normalize
    if np.max(np.abs(signal)) > 0:
        signal = signal / np.max(np.abs(signal))
    
    return signal, {
        'type': 'Surface',
        'pulses': pulse_params,
        'characteristics': {
            'frequency_range': '18-28 MHz (medium)',
            'damping': 'Medium (τ1: 0.6-1.0 μs)',
            'physical_source': 'Insulator surfaces, bushings, cable terminations'
        }
    }


def compute_spectrum(signal, fs):
    """Compute frequency spectrum of signal."""
    n = len(signal)
    freq = np.fft.rfftfreq(n, 1/fs)
    spectrum = np.abs(np.fft.rfft(signal))
    spectrum_db = 20 * np.log10(spectrum + 1e-10)
    return freq, spectrum_db


# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================

def create_pd_types_visualization():
    """
    Create comprehensive visualization of three PD signal types.
    
    Generates a multi-panel figure showing:
    - Time domain waveforms
    - Frequency spectra
    - Characteristic comparison
    """
    # Time vector
    num_samples = 2001
    t = np.linspace(0, DEFAULT_DURATION, num_samples)
    t_us = t * 1e6  # Convert to microseconds
    
    # Generate signals with fixed seeds for reproducibility
    corona_signal, corona_params = generate_corona_discharge(t, num_pulses=3, seed=42)
    internal_signal, internal_params = generate_internal_discharge(t, num_pulses=2, seed=43)
    surface_signal, surface_params = generate_surface_discharge(t, num_pulses=3, seed=44)
    
    # Compute spectra
    freq_corona, spec_corona = compute_spectrum(corona_signal, DEFAULT_FS)
    freq_internal, spec_internal = compute_spectrum(internal_signal, DEFAULT_FS)
    freq_surface, spec_surface = compute_spectrum(surface_signal, DEFAULT_FS)
    freq_mhz = freq_corona / 1e6  # Convert to MHz
    
    # Color scheme - distinctive and professional
    colors = {
        'corona': '#E63946',      # Vibrant red
        'internal': '#457B9D',    # Steel blue
        'surface': '#2A9D8F'      # Teal green
    }
    
    # Create figure with custom layout
    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(3, 3, figure=fig, height_ratios=[1, 1, 1], width_ratios=[2, 2, 1.5],
                  hspace=0.35, wspace=0.3)
    
    # Main title with decorative styling
    fig.suptitle('Partial Discharge Signal Types: Corona, Internal & Surface', 
                 fontsize=18, fontweight='bold', y=0.98,
                 color='#1D3557')
    
    # ==========================================================================
    # ROW 1: Corona Discharge
    # ==========================================================================
    ax1_time = fig.add_subplot(gs[0, 0])
    ax1_time.plot(t_us, corona_signal, color=colors['corona'], linewidth=1.0, alpha=0.9)
    ax1_time.fill_between(t_us, corona_signal, alpha=0.2, color=colors['corona'])
    ax1_time.set_title('Corona Discharge - Time Domain', fontweight='bold', color=colors['corona'])
    ax1_time.set_xlabel('Time (μs)')
    ax1_time.set_ylabel('Amplitude (normalized)')
    ax1_time.set_xlim([0, DEFAULT_DURATION * 1e6])
    ax1_time.set_ylim([-1.2, 1.2])
    
    ax1_freq = fig.add_subplot(gs[0, 1])
    ax1_freq.plot(freq_mhz, spec_corona, color=colors['corona'], linewidth=1.0)
    ax1_freq.fill_between(freq_mhz, spec_corona, -100, alpha=0.2, color=colors['corona'])
    ax1_freq.set_title('Corona Discharge - Frequency Spectrum', fontweight='bold', color=colors['corona'])
    ax1_freq.set_xlabel('Frequency (MHz)')
    ax1_freq.set_ylabel('Magnitude (dB)')
    ax1_freq.set_xlim([0, 100])
    ax1_freq.set_ylim([-40, 60])
    ax1_freq.axvspan(25, 40, alpha=0.15, color=colors['corona'], label='Dominant: 25-40 MHz')
    ax1_freq.legend(loc='upper right')
    
    # Info box for Corona
    ax1_info = fig.add_subplot(gs[0, 2])
    ax1_info.axis('off')
    corona_text = (
        "CORONA DISCHARGE\n"
        "─────────────────────\n\n"
        "Physical Source:\n"
        "• Sharp metallic protrusions\n"
        "• Corona rings & conductor tips\n"
        "• High field concentration points\n\n"
        "Signal Characteristics:\n"
        f"• Frequency: 25-40 MHz (HIGH)\n"
        f"• Decay τ₁: 0.3-0.6 μs (FAST)\n"
        f"• Rise τ₂: 0.02-0.04 μs\n\n"
        "Key Feature:\n"
        "Fast damping, high frequency\n"
        "oscillations"
    )
    ax1_info.text(0.05, 0.95, corona_text, transform=ax1_info.transAxes,
                  fontsize=10, verticalalignment='top', fontfamily='monospace',
                  bbox=dict(boxstyle='round,pad=0.5', facecolor=colors['corona'], 
                           alpha=0.1, edgecolor=colors['corona']))
    
    # ==========================================================================
    # ROW 2: Internal Discharge
    # ==========================================================================
    ax2_time = fig.add_subplot(gs[1, 0])
    ax2_time.plot(t_us, internal_signal, color=colors['internal'], linewidth=1.0, alpha=0.9)
    ax2_time.fill_between(t_us, internal_signal, alpha=0.2, color=colors['internal'])
    ax2_time.set_title('Internal Discharge - Time Domain', fontweight='bold', color=colors['internal'])
    ax2_time.set_xlabel('Time (μs)')
    ax2_time.set_ylabel('Amplitude (normalized)')
    ax2_time.set_xlim([0, DEFAULT_DURATION * 1e6])
    ax2_time.set_ylim([-1.2, 1.2])
    
    ax2_freq = fig.add_subplot(gs[1, 1])
    ax2_freq.plot(freq_mhz, spec_internal, color=colors['internal'], linewidth=1.0)
    ax2_freq.fill_between(freq_mhz, spec_internal, -100, alpha=0.2, color=colors['internal'])
    ax2_freq.set_title('Internal Discharge - Frequency Spectrum', fontweight='bold', color=colors['internal'])
    ax2_freq.set_xlabel('Frequency (MHz)')
    ax2_freq.set_ylabel('Magnitude (dB)')
    ax2_freq.set_xlim([0, 100])
    ax2_freq.set_ylim([-40, 60])
    ax2_freq.axvspan(10, 18, alpha=0.15, color=colors['internal'], label='Dominant: 10-18 MHz')
    ax2_freq.legend(loc='upper right')
    
    # Info box for Internal
    ax2_info = fig.add_subplot(gs[1, 2])
    ax2_info.axis('off')
    internal_text = (
        "INTERNAL DISCHARGE\n"
        "─────────────────────\n\n"
        "Physical Source:\n"
        "• Voids/cavities in insulation\n"
        "• Delamination in solid dielectric\n"
        "• Gas pockets in cable joints\n\n"
        "Signal Characteristics:\n"
        f"• Frequency: 10-18 MHz (LOW)\n"
        f"• Decay τ₁: 1.2-2.0 μs (SLOW)\n"
        f"• Rise τ₂: 0.1-0.2 μs\n\n"
        "Key Feature:\n"
        "Slow damping, lower frequency,\n"
        "longer duration pulses"
    )
    ax2_info.text(0.05, 0.95, internal_text, transform=ax2_info.transAxes,
                  fontsize=10, verticalalignment='top', fontfamily='monospace',
                  bbox=dict(boxstyle='round,pad=0.5', facecolor=colors['internal'], 
                           alpha=0.1, edgecolor=colors['internal']))
    
    # ==========================================================================
    # ROW 3: Surface Discharge
    # ==========================================================================
    ax3_time = fig.add_subplot(gs[2, 0])
    ax3_time.plot(t_us, surface_signal, color=colors['surface'], linewidth=1.0, alpha=0.9)
    ax3_time.fill_between(t_us, surface_signal, alpha=0.2, color=colors['surface'])
    ax3_time.set_title('Surface Discharge - Time Domain', fontweight='bold', color=colors['surface'])
    ax3_time.set_xlabel('Time (μs)')
    ax3_time.set_ylabel('Amplitude (normalized)')
    ax3_time.set_xlim([0, DEFAULT_DURATION * 1e6])
    ax3_time.set_ylim([-1.2, 1.2])
    
    ax3_freq = fig.add_subplot(gs[2, 1])
    ax3_freq.plot(freq_mhz, spec_surface, color=colors['surface'], linewidth=1.0)
    ax3_freq.fill_between(freq_mhz, spec_surface, -100, alpha=0.2, color=colors['surface'])
    ax3_freq.set_title('Surface Discharge - Frequency Spectrum', fontweight='bold', color=colors['surface'])
    ax3_freq.set_xlabel('Frequency (MHz)')
    ax3_freq.set_ylabel('Magnitude (dB)')
    ax3_freq.set_xlim([0, 100])
    ax3_freq.set_ylim([-40, 60])
    ax3_freq.axvspan(18, 28, alpha=0.15, color=colors['surface'], label='Dominant: 18-28 MHz')
    ax3_freq.legend(loc='upper right')
    
    # Info box for Surface
    ax3_info = fig.add_subplot(gs[2, 2])
    ax3_info.axis('off')
    surface_text = (
        "SURFACE DISCHARGE\n"
        "─────────────────────\n\n"
        "Physical Source:\n"
        "• Insulator surfaces\n"
        "• Cable terminations & bushings\n"
        "• Contaminated/tracking surfaces\n\n"
        "Signal Characteristics:\n"
        f"• Frequency: 18-28 MHz (MEDIUM)\n"
        f"• Decay τ₁: 0.6-1.0 μs (MEDIUM)\n"
        f"• Rise τ₂: 0.05-0.1 μs\n\n"
        "Key Feature:\n"
        "Intermediate characteristics,\n"
        "often clustered pulses"
    )
    ax3_info.text(0.05, 0.95, surface_text, transform=ax3_info.transAxes,
                  fontsize=10, verticalalignment='top', fontfamily='monospace',
                  bbox=dict(boxstyle='round,pad=0.5', facecolor=colors['surface'], 
                           alpha=0.1, edgecolor=colors['surface']))
    
    # Add timestamp and info
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    fig.text(0.99, 0.01, f'Generated: {timestamp} | Fs: 1 GHz | Duration: 2 μs',
             fontsize=8, ha='right', va='bottom', alpha=0.5)
    
    # Save figure
    save_path = SAVE_DIR / 'pd_signal_types_visualization.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()
    
    print(f"Saved: {save_path}")
    return save_path


def create_comparison_overlay():
    """
    Create an overlay comparison of all three PD types.
    """
    # Time vector
    num_samples = 2001
    t = np.linspace(0, DEFAULT_DURATION, num_samples)
    t_us = t * 1e6
    
    # Generate signals
    corona_signal, _ = generate_corona_discharge(t, num_pulses=2, seed=100)
    internal_signal, _ = generate_internal_discharge(t, num_pulses=1, seed=101)
    surface_signal, _ = generate_surface_discharge(t, num_pulses=2, seed=102)
    
    # Compute spectra
    freq_corona, spec_corona = compute_spectrum(corona_signal, DEFAULT_FS)
    freq_internal, spec_internal = compute_spectrum(internal_signal, DEFAULT_FS)
    freq_surface, spec_surface = compute_spectrum(surface_signal, DEFAULT_FS)
    freq_mhz = freq_corona / 1e6
    
    colors = {
        'corona': '#E63946',
        'internal': '#457B9D', 
        'surface': '#2A9D8F'
    }
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Comparative Analysis: Three Partial Discharge Types', 
                 fontsize=16, fontweight='bold', color='#1D3557')
    
    # Time domain overlay
    ax1 = axes[0]
    ax1.plot(t_us, corona_signal, color=colors['corona'], linewidth=1.2, 
             label='Corona (high f, fast decay)', alpha=0.85)
    ax1.plot(t_us, internal_signal, color=colors['internal'], linewidth=1.2, 
             label='Internal (low f, slow decay)', alpha=0.85)
    ax1.plot(t_us, surface_signal, color=colors['surface'], linewidth=1.2, 
             label='Surface (medium f, medium decay)', alpha=0.85)
    ax1.set_xlabel('Time (μs)')
    ax1.set_ylabel('Amplitude (normalized)')
    ax1.set_title('Time Domain Comparison', fontweight='bold')
    ax1.legend(loc='upper right')
    ax1.set_xlim([0, DEFAULT_DURATION * 1e6])
    ax1.set_ylim([-1.3, 1.3])
    ax1.grid(True, alpha=0.3)
    
    # Frequency domain overlay
    ax2 = axes[1]
    ax2.plot(freq_mhz, spec_corona, color=colors['corona'], linewidth=1.5, 
             label='Corona', alpha=0.85)
    ax2.plot(freq_mhz, spec_internal, color=colors['internal'], linewidth=1.5, 
             label='Internal', alpha=0.85)
    ax2.plot(freq_mhz, spec_surface, color=colors['surface'], linewidth=1.5, 
             label='Surface', alpha=0.85)
    
    # Frequency bands annotation
    ax2.axvspan(10, 18, alpha=0.08, color=colors['internal'])
    ax2.axvspan(18, 28, alpha=0.08, color=colors['surface'])
    ax2.axvspan(25, 40, alpha=0.08, color=colors['corona'])
    
    ax2.set_xlabel('Frequency (MHz)')
    ax2.set_ylabel('Magnitude (dB)')
    ax2.set_title('Frequency Spectrum Comparison', fontweight='bold')
    ax2.legend(loc='upper right')
    ax2.set_xlim([0, 80])
    ax2.set_ylim([-30, 60])
    ax2.grid(True, alpha=0.3)
    
    # Add annotations for frequency bands
    ax2.annotate('Internal\n10-18 MHz', xy=(14, 45), fontsize=8, ha='center',
                 color=colors['internal'], fontweight='bold')
    ax2.annotate('Surface\n18-28 MHz', xy=(23, 50), fontsize=8, ha='center',
                 color=colors['surface'], fontweight='bold')
    ax2.annotate('Corona\n25-40 MHz', xy=(32.5, 55), fontsize=8, ha='center',
                 color=colors['corona'], fontweight='bold')
    
    plt.tight_layout()
    
    save_path = SAVE_DIR / 'pd_types_comparison_overlay.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"Saved: {save_path}")
    return save_path


def create_characteristic_summary_table():
    """
    Create a visual table summarizing PD type characteristics.
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis('off')
    
    # Table data
    columns = ['Parameter', 'Corona', 'Internal', 'Surface']
    rows = [
        ['Frequency Range', '25-40 MHz\n(HIGH)', '10-18 MHz\n(LOW)', '18-28 MHz\n(MEDIUM)'],
        ['Decay τ₁', '0.3-0.6 μs\n(FAST)', '1.2-2.0 μs\n(SLOW)', '0.6-1.0 μs\n(MEDIUM)'],
        ['Rise τ₂', '0.02-0.04 μs', '0.1-0.2 μs', '0.05-0.1 μs'],
        ['Physical Source', 'Sharp points,\nConductor tips', 'Voids, Cavities,\nDelamination', 'Surface tracking,\nBushings'],
        ['Waveform Shape', 'Sharp, narrow\npulses', 'Broad, extended\npulses', 'Intermediate\nwidth pulses'],
        ['Typical Equipment', 'Overhead lines,\nCorona rings', 'Cables, Transformers,\nRotating machines', 'Insulators,\nTerminations'],
    ]
    
    colors_cells = {
        'Corona': '#FFCDD2',      # Light red
        'Internal': '#BBDEFB',    # Light blue
        'Surface': '#C8E6C9',     # Light green
        'Parameter': '#F5F5F5'    # Light gray
    }
    
    # Create table
    table = ax.table(
        cellText=rows,
        colLabels=columns,
        loc='center',
        cellLoc='center'
    )
    
    # Style the table
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 2.0)
    
    # Color header row
    header_colors = ['#424242', '#E63946', '#457B9D', '#2A9D8F']
    for col_idx, color in enumerate(header_colors):
        cell = table[(0, col_idx)]
        cell.set_facecolor(color)
        cell.set_text_props(color='white', fontweight='bold')
    
    # Color data cells
    for row_idx in range(len(rows)):
        table[(row_idx + 1, 0)].set_facecolor(colors_cells['Parameter'])
        table[(row_idx + 1, 1)].set_facecolor(colors_cells['Corona'])
        table[(row_idx + 1, 2)].set_facecolor(colors_cells['Internal'])
        table[(row_idx + 1, 3)].set_facecolor(colors_cells['Surface'])
    
    ax.set_title('Partial Discharge Signal Characteristics Summary\n', 
                 fontsize=16, fontweight='bold', color='#1D3557', pad=20)
    
    plt.tight_layout()
    
    save_path = SAVE_DIR / 'pd_types_characteristics_table.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"Saved: {save_path}")
    return save_path


def main():
    """Generate all PD signal type visualizations."""
    print("=" * 70)
    print("Partial Discharge Signal Types Visualization Generator")
    print("=" * 70)
    print(f"Output directory: {SAVE_DIR.absolute()}")
    print()
    
    print("Generating visualizations...")
    print()
    
    # Generate main visualization
    print("1. Creating main PD types visualization...")
    path1 = create_pd_types_visualization()
    
    # Generate comparison overlay
    print("2. Creating comparison overlay...")
    path2 = create_comparison_overlay()
    
    # Generate characteristics table
    print("3. Creating characteristics summary table...")
    path3 = create_characteristic_summary_table()
    
    print()
    print("=" * 70)
    print("VISUALIZATION COMPLETE!")
    print("=" * 70)
    print()
    print("Generated files:")
    print(f"  1. {path1}")
    print(f"  2. {path2}")
    print(f"  3. {path3}")
    print()
    print("PD Signal Types Summary:")
    print("  • CORONA: High frequency (25-40 MHz), fast decay - sharp protrusions")
    print("  • INTERNAL: Low frequency (10-18 MHz), slow decay - voids in insulation")  
    print("  • SURFACE: Medium frequency (18-28 MHz), medium decay - surface tracking")


if __name__ == '__main__':
    main()
