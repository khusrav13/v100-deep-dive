#!/usr/bin/env python3

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from pathlib import Path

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
COLOR_RED = '#ff0000'

class ProfessionalQuantVisualizer:
    def __init__(self, data_path: str = "../data/quantization_results.json"):
        with open(data_path, 'r') as f:
            self.data = json.load(f)
    
    def create_visualization(self, output_path: str = "../results/phase_2.png"):
        fig = plt.figure(figsize=(24, 14))
        gs = GridSpec(3, 6, figure=fig, hspace=0.45, wspace=0.5,
                     left=0.06, right=0.96, top=0.92, bottom=0.06)
        
        self.plot_compute_performance(fig, gs[0, 0:3])
        self.plot_speedup_comparison(fig, gs[0, 3:6])
        self.plot_precision_loss(fig, gs[1, 0:2])
        self.plot_memory_efficiency(fig, gs[1, 2:4])
        self.plot_tradeoff_analysis(fig, gs[1, 4:6])
        self.plot_hardware_support(fig, gs[2, 0:3])
        self.plot_recommendation(fig, gs[2, 3:6])
        
        device_name = self.data['device_info']['name']
        fig.text(0.5, 0.97, f"{device_name} - LLM QUANTIZATION: REAL COMPUTE ANALYSIS",
                ha='center', fontsize=22, fontweight='bold', color=COLOR_PRIMARY)
        
        fig.text(0.02, 0.02, f"CUDA {self.data['device_info']['cuda_version']} | Matrix: {self.data['test_config']['matrix_size']}×{self.data['test_config']['matrix_size']}",
                fontsize=9, color='#888888')
        
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='#0a0a0a')
        print(f"\nVisualization saved: {output_path}")
        plt.close()
    
    def plot_compute_performance(self, fig, gs):
        ax = fig.add_subplot(gs)
        
        perf = self.data['compute_performance']
        dtypes = ['fp32', 'fp16', 'bf16', 'int8', 'int4']
        labels = ['FP32\nBaseline', 'FP16\nTensor Core', 'BF16\nFallback', 'INT8\nSoftware', 'INT4\nSoftware']
        tflops = [perf[dt]['tflops'] for dt in dtypes]
        colors = [COLOR_PRIMARY, COLOR_CYAN, COLOR_RED, COLOR_ORANGE, COLOR_YELLOW]
        
        bars = ax.bar(range(len(dtypes)), tflops, color=colors, alpha=0.85,
                     edgecolor='white', linewidth=2, width=0.7)
        
        for bar, val in zip(bars, tflops):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, height + 0.5,
                   f'{val:.1f}', ha='center', va='bottom',
                   fontsize=12, fontweight='bold', color='white')
        
        ax.axhline(y=15, color=COLOR_PRIMARY, linestyle='--', alpha=0.4, linewidth=2)
        ax.text(len(dtypes)-0.5, 15.5, 'V100 FP32: 15 TFLOPS',
               fontsize=9, color=COLOR_PRIMARY, ha='right')
        
        ax.axhline(y=30, color=COLOR_CYAN, linestyle='--', alpha=0.4, linewidth=2)
        ax.text(len(dtypes)-0.5, 30.5, 'V100 FP16: 30 TFLOPS',
               fontsize=9, color=COLOR_CYAN, ha='right')
        
        ax.set_xticks(range(len(dtypes)))
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_ylabel('Performance (TFLOPS)', fontsize=12, fontweight='bold')
        ax.set_title('COMPUTE PERFORMANCE - REAL GEMM OPERATIONS',
                    fontsize=14, fontweight='bold', color=COLOR_PRIMARY, pad=20)
        ax.set_ylim(0, max(tflops) * 1.2)
    
    def plot_speedup_comparison(self, fig, gs):
        ax = fig.add_subplot(gs)
        
        perf = self.data['compute_performance']
        fp32_baseline = perf['fp32']['tflops']
        
        dtypes = ['fp16', 'bf16', 'int8', 'int4']
        speedups = [perf[dt]['tflops'] / fp32_baseline for dt in dtypes]
        colors = [COLOR_CYAN, COLOR_RED, COLOR_ORANGE, COLOR_YELLOW]
        labels = ['FP16\n(HW Accel)', 'BF16\n(No HW)', 'INT8\n(Software)', 'INT4\n(Software)']
        
        bars = ax.barh(range(len(dtypes)), speedups, color=colors, alpha=0.85,
                      edgecolor='white', linewidth=2, height=0.6)
        
        for bar, val in zip(bars, speedups):
            width = bar.get_width()
            ax.text(width + 0.05, bar.get_y() + bar.get_height()/2,
                   f'{val:.2f}×', va='center', ha='left',
                   fontsize=12, fontweight='bold', color='white')
        
        ax.axvline(x=1.0, color='white', linestyle='--', alpha=0.5, linewidth=2)
        ax.text(1.05, len(dtypes)-0.5, 'FP32 Baseline',
               fontsize=9, color='white', va='top', rotation=90)
        
        ax.set_yticks(range(len(dtypes)))
        ax.set_yticklabels(labels, fontsize=10)
        ax.set_xlabel('Speedup vs FP32', fontsize=12, fontweight='bold')
        ax.set_title('SPEEDUP COMPARISON',
                    fontsize=14, fontweight='bold', color=COLOR_PRIMARY, pad=20)
        ax.set_xlim(0, max(speedups) * 1.15)
    
    def plot_precision_loss(self, fig, gs):
        ax = fig.add_subplot(gs)
        
        prec = self.data['precision_loss']
        dtypes = ['fp16', 'bf16', 'int8', 'int4']
        snr_vals = [prec[dt]['snr_db'] for dt in dtypes]
        colors = [COLOR_CYAN, COLOR_RED, COLOR_ORANGE, COLOR_YELLOW]
        
        bars = ax.bar(range(len(dtypes)), snr_vals, color=colors, alpha=0.85,
                     edgecolor='white', linewidth=2, width=0.7)
        
        for bar, val in zip(bars, snr_vals):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, height + 1,
                   f'{val:.1f}', ha='center', va='bottom',
                   fontsize=11, fontweight='bold', color='white')
        
        ax.set_xticks(range(len(dtypes)))
        ax.set_xticklabels([dt.upper() for dt in dtypes], fontsize=11)
        ax.set_ylabel('SNR (dB)', fontsize=12, fontweight='bold')
        ax.set_title('PRECISION QUALITY\nSNR = 10·log₁₀(σ²/MSE)',
                    fontsize=13, fontweight='bold', color=COLOR_PRIMARY, pad=15)
        ax.set_ylim(0, max(snr_vals) * 1.15)
        
        ax.text(0.5, 0.05, 'Higher = Better',
               transform=ax.transAxes, ha='center',
               fontsize=9, color=COLOR_YELLOW, style='italic')
    
    def plot_memory_efficiency(self, fig, gs):
        ax = fig.add_subplot(gs)
        
        mem = self.data['memory_footprint']
        dtypes = ['fp32', 'fp16', 'bf16', 'int8', 'int4']
        memory_mb = [mem[dt] for dt in dtypes]
        colors = [COLOR_PRIMARY, COLOR_CYAN, COLOR_RED, COLOR_ORANGE, COLOR_YELLOW]
        
        bars = ax.bar(range(len(dtypes)), memory_mb, color=colors, alpha=0.85,
                     edgecolor='white', linewidth=2, width=0.7)
        
        for bar, val in zip(bars, memory_mb):
            height = bar.get_height()
            compression = mem['fp32'] / val
            ax.text(bar.get_x() + bar.get_width()/2, height + 1,
                   f'{val:.1f}\n({compression:.1f}×)',
                   ha='center', va='bottom', fontsize=10,
                   fontweight='bold', color='white')
        
        ax.set_xticks(range(len(dtypes)))
        ax.set_xticklabels([dt.upper() for dt in dtypes], fontsize=11)
        ax.set_ylabel('Memory (MB)', fontsize=12, fontweight='bold')
        ax.set_title('MEMORY FOOTPRINT',
                    fontsize=13, fontweight='bold', color=COLOR_PRIMARY, pad=15)
        ax.set_ylim(0, max(memory_mb) * 1.25)
        
        ax.text(0.5, 0.05, 'Lower = Better',
               transform=ax.transAxes, ha='center',
               fontsize=9, color=COLOR_YELLOW, style='italic')
    
    def plot_tradeoff_analysis(self, fig, gs):
        ax = fig.add_subplot(gs)
        
        perf = self.data['compute_performance']
        prec = self.data['precision_loss']
        mem = self.data['memory_footprint']
        
        dtypes = ['fp16', 'bf16', 'int8', 'int4']
        colors = [COLOR_CYAN, COLOR_RED, COLOR_ORANGE, COLOR_YELLOW]
        
        for dt, color in zip(dtypes, colors):
            tflops = perf[dt]['tflops']
            snr = prec[dt]['snr_db']
            size = (mem['fp32'] / mem[dt]) * 200
            
            ax.scatter(snr, tflops, s=size, c=color, alpha=0.7,
                      edgecolors='white', linewidth=2.5)
            
            ax.annotate(f'{dt.upper()}\n{mem[dt]:.1f}MB',
                       xy=(snr, tflops), xytext=(10, 10),
                       textcoords='offset points', fontsize=10,
                       fontweight='bold', color='white',
                       bbox=dict(boxstyle='round,pad=0.5', fc=color, alpha=0.4,
                                edgecolor='white', linewidth=1.5))
        
        ax.set_xlabel('Precision (SNR dB)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Performance (TFLOPS)', fontsize=12, fontweight='bold')
        ax.set_title('PRECISION vs PERFORMANCE',
                    fontsize=13, fontweight='bold', color=COLOR_PRIMARY, pad=15)
        
        ax.text(0.98, 0.05, 'Optimal: Top-Right',
               transform=ax.transAxes, ha='right', va='bottom',
               fontsize=9, color=COLOR_YELLOW,
               bbox=dict(boxstyle='round,pad=0.5', facecolor='#1a1a1a',
                        edgecolor=COLOR_YELLOW, linewidth=2))
    
    def plot_hardware_support(self, fig, gs):
        ax = fig.add_subplot(gs)
        ax.axis('off')
        
        specs = self.data['precision_specs']
        
        y_pos = 0.95
        ax.text(0.5, y_pos, 'HARDWARE ACCELERATION STATUS',
               ha='center', fontsize=14, fontweight='bold',
               color=COLOR_PRIMARY, transform=ax.transAxes)
        
        y_pos -= 0.12
        
        dtypes_info = [
            ('FP32', specs['fp32']['hardware_support'], COLOR_PRIMARY, '✓'),
            ('FP16', specs['fp16']['hardware_support'], COLOR_CYAN, '✓'),
            ('BF16', specs['bf16']['hardware_support'], COLOR_RED, '✗'),
            ('INT8', specs['int8']['hardware_support'], COLOR_ORANGE, '◐'),
            ('INT4', specs['int4']['hardware_support'], COLOR_YELLOW, '◐')
        ]
        
        for dtype, hw_support, color, symbol in dtypes_info:
            ax.text(0.05, y_pos, symbol, fontsize=20, color=color,
                   transform=ax.transAxes, fontweight='bold')
            ax.text(0.12, y_pos, f'{dtype}:', fontsize=12,
                   color='white', transform=ax.transAxes, fontweight='bold')
            ax.text(0.25, y_pos, hw_support, fontsize=11,
                   color=color, transform=ax.transAxes)
            y_pos -= 0.10
        
        y_pos -= 0.05
        ax.text(0.05, y_pos, 'Legend:', fontsize=11,
               color=COLOR_PRIMARY, transform=ax.transAxes, fontweight='bold')
        y_pos -= 0.08
        ax.text(0.05, y_pos, '✓ = Full Hardware Support',
               fontsize=10, color='white', transform=ax.transAxes)
        y_pos -= 0.08
        ax.text(0.05, y_pos, '✗ = No Hardware (Fallback)',
               fontsize=10, color='white', transform=ax.transAxes)
        y_pos -= 0.08
        ax.text(0.05, y_pos, '◐ = Software Emulation',
               fontsize=10, color='white', transform=ax.transAxes)
    
    def plot_recommendation(self, fig, gs):
        ax = fig.add_subplot(gs)
        ax.axis('off')
        
        perf = self.data['compute_performance']
        prec = self.data['precision_loss']
        
        y_pos = 0.95
        ax.text(0.5, y_pos, 'V100 LLM INFERENCE RECOMMENDATION',
               ha='center', fontsize=14, fontweight='bold',
               color=COLOR_PRIMARY, transform=ax.transAxes)
        
        y_pos -= 0.15
        
        ax.add_patch(mpatches.Rectangle((0.05, y_pos - 0.12), 0.9, 0.14,
                                       facecolor=COLOR_CYAN, alpha=0.15,
                                       edgecolor=COLOR_CYAN, linewidth=3,
                                       transform=ax.transAxes))
        ax.text(0.5, y_pos, '✓ RECOMMENDED: FP16',
               ha='center', fontsize=13, fontweight='bold',
               color=COLOR_CYAN, transform=ax.transAxes)
        y_pos -= 0.06
        fp16_tflops = perf['fp16']['tflops']
        fp16_snr = prec['fp16']['snr_db']
        ax.text(0.5, y_pos, f'{fp16_tflops:.1f} TFLOPS | {fp16_snr:.1f} dB SNR | Hardware Accelerated',
               ha='center', fontsize=11, color='white',
               transform=ax.transAxes)
        
        y_pos -= 0.18
        
        ax.add_patch(mpatches.Rectangle((0.05, y_pos - 0.12), 0.9, 0.14,
                                       facecolor=COLOR_RED, alpha=0.15,
                                       edgecolor=COLOR_RED, linewidth=3,
                                       transform=ax.transAxes))
        ax.text(0.5, y_pos, '✗ AVOID: BF16',
               ha='center', fontsize=13, fontweight='bold',
               color=COLOR_RED, transform=ax.transAxes)
        y_pos -= 0.06
        bf16_tflops = perf['bf16']['tflops']
        ax.text(0.5, y_pos, f'{bf16_tflops:.1f} TFLOPS | No HW Support | Falls back to FP32',
               ha='center', fontsize=11, color='white',
               transform=ax.transAxes)
        
        y_pos -= 0.18
        
        ax.add_patch(mpatches.Rectangle((0.05, y_pos - 0.16), 0.9, 0.18,
                                       facecolor=COLOR_ORANGE, alpha=0.15,
                                       edgecolor=COLOR_ORANGE, linewidth=3,
                                       transform=ax.transAxes))
        ax.text(0.5, y_pos, '◐ CONDITIONAL: INT8/INT4',
               ha='center', fontsize=13, fontweight='bold',
               color=COLOR_ORANGE, transform=ax.transAxes)
        y_pos -= 0.06
        ax.text(0.5, y_pos, 'Use when memory severely constrained',
               ha='center', fontsize=11, color='white',
               transform=ax.transAxes)
        y_pos -= 0.05
        ax.text(0.5, y_pos, 'Accept slower inference + quality loss',
               ha='center', fontsize=10, color='white',
               transform=ax.transAxes, style='italic')
        
        y_pos -= 0.12
        ax.text(0.5, y_pos, 'Final Verdict: FP16 optimal for V100',
               ha='center', fontsize=12, fontweight='bold',
               color=COLOR_YELLOW, transform=ax.transAxes,
               bbox=dict(boxstyle='round,pad=0.8', facecolor='#1a1a1a',
                        edgecolor=COLOR_YELLOW, linewidth=2.5))

def main():
    print("Loading quantization results...")
    visualizer = ProfessionalQuantVisualizer()
    
    print("Creating professional visualization...")
    visualizer.create_visualization()
    
    print("Complete")

if __name__ == "__main__":
    main()