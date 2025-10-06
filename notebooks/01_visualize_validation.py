#!/usr/bin/env python3
"""
Professional V100 Deep Analysis Visualization
"""

import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import numpy as np

plt.style.use('dark_background')
plt.rcParams['figure.facecolor'] = '#0a0a0a'
plt.rcParams['axes.facecolor'] = '#1a1a1a'
plt.rcParams['font.family'] = 'DejaVu Sans Mono'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.2
plt.rcParams['grid.color'] = '#00ff00'
plt.rcParams['axes.labelcolor'] = '#00ff00'
plt.rcParams['xtick.color'] = '#ffffff'
plt.rcParams['ytick.color'] = '#ffffff'

COLOR_PRIMARY = '#00ff00'
COLOR_CYAN = '#00ffff'
COLOR_MAGENTA = '#ff00ff'
COLOR_YELLOW = '#ffff00'
COLOR_ORANGE = '#ff8800'

def load_data():
    with open('/workspace/results/deep_validation.json', 'r') as f:
        return json.load(f)

def create_visualization(data):
    fig = plt.figure(figsize=(24, 14))
    gs = GridSpec(3, 6, figure=fig, hspace=0.4, wspace=0.5, 
                  left=0.05, right=0.95, top=0.92, bottom=0.06)
    
    plot_compute_performance(fig, gs[0, 0:3], data)
    plot_precision_comparison(fig, gs[0, 3:6], data)
    plot_memory_bandwidth(fig, gs[1, 0:3], data)
    plot_thermal_power(fig, gs[1, 3:6], data)
    plot_efficiency_metrics(fig, gs[2, 0:4], data)
    plot_system_info(fig, gs[2, 4:6], data)
    
    gpu_name = data['cuda_info']['device']['name']
    fig.text(0.5, 0.97, f"{gpu_name} - COMPREHENSIVE PERFORMANCE ANALYSIS", 
             ha='center', fontsize=24, fontweight='bold', color=COLOR_PRIMARY)
    
    timestamp = data['timestamp'].split('T')[0]
    cuda_ver = data['cuda_info']['cuda_version']
    pytorch_ver = data['cuda_info']['pytorch_version']
    fig.text(0.02, 0.02, f"CUDA {cuda_ver} | PyTorch {pytorch_ver} | Generated: {timestamp}", 
             fontsize=9, color='#888888')
    
    plt.savefig('/workspace/results/v100_analysis.png', 
                dpi=300, bbox_inches='tight', facecolor='#0a0a0a')
    print("Visualization saved: /workspace/results/v100_analysis.png")

def plot_compute_performance(fig, gs, data):
    ax = fig.add_subplot(gs)
    
    fp32_data = data['compute_performance']['fp32']
    fp16_data = data['compute_performance']['fp16']
    
    sizes = [512, 1024, 2048, 4096]
    fp32_perf = [fp32_data[f'size_{s}']['tflops'] for s in sizes]
    fp16_perf = [fp16_data[f'size_{s}']['tflops'] for s in sizes]
    
    x = np.arange(len(sizes))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, fp32_perf, width, label='FP32 Measured', 
                   color=COLOR_MAGENTA, alpha=0.9, edgecolor='white', linewidth=1.5)
    bars2 = ax.bar(x + width/2, fp16_perf, width, label='FP16 Measured', 
                   color=COLOR_CYAN, alpha=0.9, edgecolor='white', linewidth=1.5)
    
    for bar in bars1:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height + 1.5,
                f'{height:.1f}', ha='center', va='bottom', 
                fontsize=10, fontweight='bold', color='white')
    
    for bar in bars2:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height + 1.5,
                f'{height:.1f}', ha='center', va='bottom', 
                fontsize=10, fontweight='bold', color='white')
    
    ax.axhline(y=15, color=COLOR_MAGENTA, linestyle='--', alpha=0.4, linewidth=2)
    ax.text(len(sizes)-0.5, 16, 'V100 FP32 Spec: 15 TFLOPS', 
            fontsize=9, color=COLOR_MAGENTA, ha='right')
    
    ax.axhline(y=30, color=COLOR_CYAN, linestyle='--', alpha=0.4, linewidth=2)
    ax.text(len(sizes)-0.5, 31.5, 'V100 FP16 Spec: 30 TFLOPS', 
            fontsize=9, color=COLOR_CYAN, ha='right')
    
    ax.set_xlabel('Matrix Size', fontsize=12, fontweight='bold')
    ax.set_ylabel('Performance (TFLOPS)', fontsize=12, fontweight='bold')
    ax.set_title('COMPUTE PERFORMANCE - MATRIX MULTIPLICATION', 
                 fontsize=14, fontweight='bold', color=COLOR_PRIMARY, pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{s}×{s}' for s in sizes], fontsize=11)
    ax.legend(loc='upper left', fontsize=10, framealpha=0.9)
    ax.set_ylim(0, max(fp16_perf) * 1.15)

def plot_precision_comparison(fig, gs, data):
    ax = fig.add_subplot(gs)
    
    peak = data['compute_performance']['peak']
    
    labels = ['FP32\nMeasured', 'FP16\nMeasured', 'FP32\nSpec', 'FP16\nSpec', 'FP16\nTensor Core\nSpec']
    values = [peak['fp32_tflops'], peak['fp16_tflops'], 15, 30, 125]
    colors = [COLOR_MAGENTA, COLOR_CYAN, COLOR_MAGENTA, COLOR_CYAN, COLOR_PRIMARY]
    alphas = [1.0, 1.0, 0.35, 0.35, 0.35]
    
    x = np.arange(len(labels))
    
    for i in range(len(labels)):
        bar = ax.bar(i, values[i], color=colors[i], alpha=alphas[i], 
                    edgecolor='white', linewidth=2, width=0.7)
        ax.text(i, values[i] + 3, f'{values[i]:.1f}', 
               ha='center', va='bottom', fontsize=11, fontweight='bold', color='white')
    
    speedup = peak['speedup']
    ax.text(0.5, 0.92, f'FP16 Speedup: {speedup}×', 
            transform=ax.transAxes, ha='center', va='top',
            fontsize=13, fontweight='bold', color=COLOR_YELLOW,
            bbox=dict(boxstyle='round,pad=0.8', facecolor='#1a1a1a', 
                     edgecolor=COLOR_YELLOW, linewidth=2.5))
    
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel('Performance (TFLOPS)', fontsize=12, fontweight='bold')
    ax.set_title('PRECISION PERFORMANCE COMPARISON', 
                 fontsize=14, fontweight='bold', color=COLOR_PRIMARY, pad=20)
    ax.set_ylim(0, 140)

def plot_memory_bandwidth(fig, gs, data):
    ax = fig.add_subplot(gs)
    
    bw_data = data['memory_bandwidth']
    sizes = [128, 512, 1024, 2048]
    bandwidths = [bw_data[f'{s}mb']['bandwidth_gbs'] for s in sizes]
    
    ax.plot(sizes, bandwidths, marker='o', linewidth=3, markersize=12,
            color=COLOR_CYAN, markerfacecolor=COLOR_YELLOW, 
            markeredgewidth=2.5, markeredgecolor='white', label='Measured')
    
    peak = bw_data['peak']['measured_gbs']
    theoretical = bw_data['peak']['theoretical_gbs']
    
    ax.axhline(y=theoretical, color=COLOR_MAGENTA, linestyle='--', 
               linewidth=2.5, alpha=0.5)
    ax.text(sizes[-1], theoretical + 20, f'Theoretical: {theoretical} GB/s', 
            fontsize=10, color=COLOR_MAGENTA, ha='right', va='bottom')
    
    ax.axhline(y=peak, color=COLOR_PRIMARY, linestyle=':', 
               linewidth=2.5, alpha=0.7)
    ax.text(sizes[-1], peak - 20, f'Peak Measured: {peak} GB/s', 
            fontsize=10, color=COLOR_PRIMARY, ha='right', va='top')
    
    ax.fill_between(sizes, bandwidths, alpha=0.25, color=COLOR_CYAN)
    
    efficiency = bw_data['peak']['efficiency_percent']
    ax.text(0.5, 0.92, f'Efficiency: {efficiency}%', 
            transform=ax.transAxes, ha='center', va='top',
            fontsize=13, fontweight='bold', color=COLOR_YELLOW,
            bbox=dict(boxstyle='round,pad=0.8', facecolor='#1a1a1a', 
                     edgecolor=COLOR_YELLOW, linewidth=2.5))
    
    ax.set_xlabel('Transfer Size (MB)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Bandwidth (GB/s)', fontsize=12, fontweight='bold')
    ax.set_title('MEMORY BANDWIDTH TEST', 
                 fontsize=14, fontweight='bold', color=COLOR_PRIMARY, pad=20)
    ax.set_ylim(0, 950)

def plot_thermal_power(fig, gs, data):
    ax1 = fig.add_subplot(gs)
    ax2 = ax1.twinx()
    
    thermal = data['thermal_analysis']
    samples = len(thermal['temperature']['samples'])
    time_points = np.linspace(0, 30, samples)
    
    temps = thermal['temperature']['samples']
    powers = thermal['power']['samples']
    
    line1 = ax1.plot(time_points, temps, color=COLOR_ORANGE, linewidth=3, 
                     label='Temperature', zorder=3)
    ax1.fill_between(time_points, temps, alpha=0.3, color=COLOR_ORANGE, zorder=2)
    
    line2 = ax2.plot(time_points, powers, color=COLOR_YELLOW, linewidth=3, 
                     label='Power', zorder=3)
    ax2.fill_between(time_points, powers, alpha=0.3, color=COLOR_YELLOW, zorder=2)
    
    ax1.set_xlabel('Time (seconds)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Temperature (°C)', fontsize=12, fontweight='bold', color=COLOR_ORANGE)
    ax1.tick_params(axis='y', labelcolor=COLOR_ORANGE, colors=COLOR_ORANGE)
    ax1.spines['left'].set_color(COLOR_ORANGE)
    
    ax2.set_ylabel('Power (W)', fontsize=12, fontweight='bold', color=COLOR_YELLOW)
    ax2.tick_params(axis='y', labelcolor=COLOR_YELLOW, colors=COLOR_YELLOW)
    ax2.spines['right'].set_color(COLOR_YELLOW)
    
    ax1.set_title('THERMAL & POWER UNDER SUSTAINED LOAD (30s)', 
                  fontsize=14, fontweight='bold', color=COLOR_PRIMARY, pad=20)
    
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper left', fontsize=10, framealpha=0.9)
    
    avg_temp = thermal['temperature']['avg_c']
    avg_power = thermal['power']['avg_w']
    max_temp = thermal['temperature']['max_c']
    max_power = thermal['power']['max_w']
    
    info_text = f'Avg: {avg_temp}°C / {avg_power}W\nMax: {max_temp}°C / {max_power}W'
    ax1.text(0.98, 0.05, info_text, transform=ax1.transAxes, 
             ha='right', va='bottom', fontsize=10, color='white',
             bbox=dict(boxstyle='round,pad=0.8', facecolor='#1a1a1a', 
                      edgecolor=COLOR_CYAN, linewidth=2))

def plot_efficiency_metrics(fig, gs, data):
    ax = fig.add_subplot(gs)
    
    bw_eff = data['memory_bandwidth']['peak']['efficiency_percent']
    fp32_eff = (data['compute_performance']['peak']['fp32_tflops'] / 15) * 100
    fp16_eff = (data['compute_performance']['peak']['fp16_tflops'] / 30) * 100
    
    metrics = [
        ('Memory Bandwidth', bw_eff, COLOR_CYAN),
        ('FP32 Compute', fp32_eff, COLOR_MAGENTA),
        ('FP16 Compute', fp16_eff, COLOR_YELLOW)
    ]
    
    y_positions = [0.7, 0.45, 0.2]
    
    for (label, value, color), y_pos in zip(metrics, y_positions):
        ax.text(0.02, y_pos + 0.12, label, fontsize=13, fontweight='bold', 
                color=COLOR_PRIMARY, transform=ax.transAxes)
        
        bar_width = 0.96
        bar_height = 0.08
        
        ax.add_patch(mpatches.Rectangle((0.02, y_pos), bar_width, bar_height,
                                        facecolor='#1a1a1a', edgecolor=color, 
                                        linewidth=3, transform=ax.transAxes))
        
        fill_width = bar_width * (min(value, 100) / 100)
        ax.add_patch(mpatches.Rectangle((0.02, y_pos), fill_width, bar_height,
                                        facecolor=color, alpha=0.8, 
                                        transform=ax.transAxes))
        
        ax.text(0.5, y_pos + 0.04, f'{value:.1f}%', 
                ha='center', va='center', fontsize=14, fontweight='bold',
                color='white', transform=ax.transAxes,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='black', 
                         edgecolor='white', linewidth=1))
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    ax.set_title('EFFICIENCY vs THEORETICAL PEAK', 
                 fontsize=14, fontweight='bold', color=COLOR_PRIMARY, pad=20)

def plot_system_info(fig, gs, data):
    ax = fig.add_subplot(gs)
    ax.axis('off')
    
    device = data['cuda_info']['device']
    initial = data['initial_state']
    peak = data['compute_performance']['peak']
    bw = data['memory_bandwidth']['peak']
    
    info_lines = [
        ('HARDWARE SPECIFICATIONS', COLOR_PRIMARY, 14, 'bold'),
        ('', 'white', 10, 'normal'),
        (f"GPU: {device['name']}", 'white', 11, 'normal'),
        (f"Compute Capability: {device['compute_capability']}", 'white', 10, 'normal'),
        (f"Multiprocessors: {device['multiprocessors']}", 'white', 10, 'normal'),
        (f"CUDA Cores: {device['cuda_cores']}", 'white', 10, 'normal'),
        (f"Memory: {device['total_memory_gb']:.0f} GB HBM2", 'white', 10, 'normal'),
        ('', 'white', 10, 'normal'),
        ('PERFORMANCE RESULTS', COLOR_PRIMARY, 14, 'bold'),
        ('', 'white', 10, 'normal'),
        (f"FP32: {peak['fp32_tflops']} TFLOPS", COLOR_MAGENTA, 11, 'bold'),
        (f"FP16: {peak['fp16_tflops']} TFLOPS", COLOR_CYAN, 11, 'bold'),
        (f"Memory BW: {bw['measured_gbs']} GB/s", COLOR_YELLOW, 11, 'bold'),
        ('', 'white', 10, 'normal'),
        ('OPERATING CONDITIONS', COLOR_PRIMARY, 14, 'bold'),
        ('', 'white', 10, 'normal'),
        (f"Power: {initial['power_usage_w']}W / {initial['power_limit_w']}W", 'white', 10, 'normal'),
        (f"Temperature: {initial['temperature_c']}°C", 'white', 10, 'normal'),
        (f"Memory Used: {initial['memory']['used_gb']} GB", 'white', 10, 'normal'),
    ]
    
    y = 0.95
    for text, color, size, weight in info_lines:
        ax.text(0.05, y, text, fontsize=size, fontweight=weight,
               color=color, transform=ax.transAxes, verticalalignment='top')
        y -= 0.048

def main():
    print("Loading validation data...")
    data = load_data()
    
    print("Creating professional visualization...")
    create_visualization(data)
    
    print("Complete")

if __name__ == "__main__":
    main()