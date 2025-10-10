"""
Phase 3: Inference Benchmark Visualizations
Creates professional, publication-ready visualizations for GitHub.
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

plt.style.use('dark_background')

class InferenceVisualizer:
    """Create professional visualizations for inference benchmarks."""
    
    def __init__(self, results_path="../data/phase3_inference_results.json"):
        """Load benchmark results."""
        with open(results_path, 'r') as f:
            self.results = json.load(f)
        
        self.colors = {
            'primary': '#00D9FF',
            'secondary': '#FF3366',
            'accent': '#FFD700',
            'success': '#00FF88',
            'grid': '#2A2A2A',
            'text': '#E0E0E0'
        }
        
        plt.rcParams.update({
            'font.size': 10,
            'axes.labelsize': 11,
            'axes.titlesize': 12,
            'xtick.labelsize': 9,
            'ytick.labelsize': 9,
            'legend.fontsize': 9,
            'figure.titlesize': 14,
            'axes.facecolor': '#1A1A1A',
            'figure.facecolor': '#0D0D0D',
            'axes.edgecolor': '#333333',
            'grid.color': self.colors['grid'],
            'text.color': self.colors['text'],
            'axes.labelcolor': self.colors['text'],
            'xtick.color': self.colors['text'],
            'ytick.color': self.colors['text']
        })
    
    def create_latency_throughput_dashboard(self, output_path="../results/phase3_latency_throughput.png"):
        """
        Create comprehensive dashboard showing latency and throughput metrics.
        """
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.35, 
                              left=0.08, right=0.95, top=0.93, bottom=0.07)
        
        fig.suptitle('Gemma 3 1B Inference Performance on V100 - Latency & Throughput Analysis', 
                     fontsize=16, fontweight='bold', color=self.colors['primary'])
        
        # 1. Latency by prompt length (top left)
        ax1 = fig.add_subplot(gs[0, 0])
        self._plot_latency_by_prompt_length(ax1)
        
        # 2. Tokens per second by generation length (top middle)
        ax2 = fig.add_subplot(gs[0, 1])
        self._plot_tokens_per_second(ax2)
        
        # 3. Time per token heatmap (top right)
        ax3 = fig.add_subplot(gs[0, 2])
        self._plot_latency_heatmap(ax3)
        
        # 4. Batch throughput scaling (middle left, spans 2 columns)
        ax4 = fig.add_subplot(gs[1, :2])
        self._plot_batch_throughput(ax4)
        
        # 5. Throughput efficiency (middle right)
        ax5 = fig.add_subplot(gs[1, 2])
        self._plot_throughput_efficiency(ax5)
        
        # 6. Summary metrics (bottom, spans all columns)
        ax6 = fig.add_subplot(gs[2, :])
        self._plot_summary_metrics(ax6)
        
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='#0D0D0D')
        print(f"Saved: {output_path}")
        plt.close()
    
    def create_memory_optimization_dashboard(self, output_path="../results/phase3_memory_optimization.png"):
        """
        Create dashboard showing KV cache growth and batch size optimization.
        """
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3,
                              left=0.08, right=0.95, top=0.93, bottom=0.07)
        
        fig.suptitle('Gemma 3 1B Memory & Optimization Analysis on V100', 
                     fontsize=16, fontweight='bold', color=self.colors['secondary'])
        
        # 1. KV cache growth (top left)
        ax1 = fig.add_subplot(gs[0, 0])
        self._plot_kv_cache_growth(ax1)
        
        # 2. Memory breakdown by sequence length (top right)
        ax2 = fig.add_subplot(gs[0, 1])
        self._plot_memory_breakdown(ax2)
        
        # 3. Batch size optimization (bottom left)
        ax3 = fig.add_subplot(gs[1, 0])
        self._plot_batch_optimization(ax3)
        
        # 4. Performance vs memory tradeoff (bottom right)
        ax4 = fig.add_subplot(gs[1, 1])
        self._plot_performance_memory_tradeoff(ax4)
        
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='#0D0D0D')
        print(f"Saved: {output_path}")
        plt.close()
    
    def _plot_latency_by_prompt_length(self, ax):
        """Plot latency vs prompt length for different generation lengths."""
        latency_data = self.results['latency_tests']
        
        prompt_lengths = sorted(set(d['prompt_target_length'] for d in latency_data))
        gen_lengths = sorted(set(d['generation_target_length'] for d in latency_data))
        
        for gen_len in gen_lengths:
            latencies = []
            for prompt_len in prompt_lengths:
                matches = [d for d in latency_data 
                          if d['prompt_target_length'] == prompt_len 
                          and d['generation_target_length'] == gen_len]
                if matches:
                    latencies.append(matches[0]['time_per_token'] * 1000)
            
            ax.plot(prompt_lengths, latencies, marker='o', linewidth=2, 
                   markersize=6, label=f'{gen_len} tokens', alpha=0.9)
        
        ax.set_xlabel('Prompt Length (tokens)', fontweight='bold')
        ax.set_ylabel('Latency (ms/token)', fontweight='bold')
        ax.set_title('Latency vs Prompt Length', fontweight='bold', pad=10)
        ax.legend(title='Generation Length', framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xscale('log')
    
    def _plot_tokens_per_second(self, ax):
        """Plot throughput by generation length."""
        latency_data = self.results['latency_tests']
        
        gen_lengths = sorted(set(d['generation_target_length'] for d in latency_data))
        
        avg_throughput = []
        for gen_len in gen_lengths:
            matches = [d['tokens_per_second'] for d in latency_data 
                      if d['generation_target_length'] == gen_len]
            avg_throughput.append(np.mean(matches))
        
        bars = ax.bar(range(len(gen_lengths)), avg_throughput, 
                     color=self.colors['primary'], alpha=0.8, edgecolor='white', linewidth=1.5)
        
        for i, (bar, val) in enumerate(zip(bars, avg_throughput)):
            ax.text(i, val + 0.5, f'{val:.1f}', ha='center', va='bottom', 
                   fontweight='bold', fontsize=10)
        
        ax.set_xlabel('Generation Length (tokens)', fontweight='bold')
        ax.set_ylabel('Tokens/Second', fontweight='bold')
        ax.set_title('Throughput by Generation Length', fontweight='bold', pad=10)
        ax.set_xticks(range(len(gen_lengths)))
        ax.set_xticklabels(gen_lengths)
        ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    def _plot_latency_heatmap(self, ax):
        """Create heatmap of latency by prompt and generation length."""
        latency_data = self.results['latency_tests']
        
        prompt_lengths = sorted(set(d['prompt_target_length'] for d in latency_data))
        gen_lengths = sorted(set(d['generation_target_length'] for d in latency_data))
        
        heatmap_data = np.zeros((len(gen_lengths), len(prompt_lengths)))
        
        for i, gen_len in enumerate(gen_lengths):
            for j, prompt_len in enumerate(prompt_lengths):
                matches = [d for d in latency_data 
                          if d['prompt_target_length'] == prompt_len 
                          and d['generation_target_length'] == gen_len]
                if matches:
                    heatmap_data[i, j] = matches[0]['time_per_token'] * 1000
        
        im = ax.imshow(heatmap_data, cmap='plasma', aspect='auto', interpolation='nearest')
        
        ax.set_xticks(range(len(prompt_lengths)))
        ax.set_yticks(range(len(gen_lengths)))
        ax.set_xticklabels(prompt_lengths)
        ax.set_yticklabels(gen_lengths)
        ax.set_xlabel('Prompt Length', fontweight='bold')
        ax.set_ylabel('Generation Length', fontweight='bold')
        ax.set_title('Latency Heatmap (ms/token)', fontweight='bold', pad=10)
        
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('ms/token', rotation=270, labelpad=15, fontweight='bold')
    
    def _plot_batch_throughput(self, ax):
        """Plot throughput scaling with batch size."""
        throughput_data = [d for d in self.results['throughput_tests'] if d['success']]
        
        batch_sizes = [d['batch_size'] for d in throughput_data]
        throughputs = [d['throughput_tokens_per_sec'] for d in throughput_data]
        
        ax.plot(batch_sizes, throughputs, marker='o', linewidth=3, markersize=8,
               color=self.colors['success'], label='Actual Throughput', alpha=0.9)
        
        ideal = [throughputs[0] * bs for bs in batch_sizes]
        ax.plot(batch_sizes, ideal, linestyle='--', linewidth=2, 
               color=self.colors['accent'], label='Ideal Linear Scaling', alpha=0.7)
        
        max_throughput = max(throughputs)
        max_batch = batch_sizes[throughputs.index(max_throughput)]
        ax.axvline(max_batch, color=self.colors['secondary'], linestyle=':', 
                  linewidth=2, label=f'Peak at batch={max_batch}', alpha=0.8)
        
        ax.set_xlabel('Batch Size', fontweight='bold')
        ax.set_ylabel('Throughput (tokens/sec)', fontweight='bold')
        ax.set_title('Batch Throughput Scaling', fontweight='bold', pad=10)
        ax.legend(framealpha=0.9, loc='upper left')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xscale('log', base=2)
    
    def _plot_throughput_efficiency(self, ax):
        """Plot efficiency relative to batch size."""
        throughput_data = [d for d in self.results['throughput_tests'] if d['success']]
        
        batch_sizes = [d['batch_size'] for d in throughput_data]
        throughputs = [d['throughput_tokens_per_sec'] for d in throughput_data]
        
        base_throughput = throughputs[0]
        efficiency = [(t / (base_throughput * bs)) * 100 
                     for t, bs in zip(throughputs, batch_sizes)]
        
        bars = ax.bar(range(len(batch_sizes)), efficiency, 
                     color=self.colors['accent'], alpha=0.8, edgecolor='white', linewidth=1.5)
        
        for i, (bar, val) in enumerate(zip(bars, efficiency)):
            ax.text(i, val + 2, f'{val:.0f}%', ha='center', va='bottom', 
                   fontweight='bold', fontsize=9)
        
        ax.axhline(100, color=self.colors['secondary'], linestyle='--', 
                  linewidth=2, label='Ideal (100%)', alpha=0.7)
        
        ax.set_xlabel('Batch Size', fontweight='bold')
        ax.set_ylabel('Efficiency (%)', fontweight='bold')
        ax.set_title('Batching Efficiency', fontweight='bold', pad=10)
        ax.set_xticks(range(len(batch_sizes)))
        ax.set_xticklabels(batch_sizes)
        ax.set_ylim(0, 120)
        ax.legend(framealpha=0.9)
        ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    def _plot_summary_metrics(self, ax):
        """Display key summary metrics."""
        ax.axis('off')
        
        latency_data = self.results['latency_tests']
        throughput_data = [d for d in self.results['throughput_tests'] if d['success']]
        
        avg_latency = np.mean([d['time_per_token'] * 1000 for d in latency_data])
        avg_throughput = np.mean([d['tokens_per_second'] for d in latency_data])
        peak_throughput = max([d['throughput_tokens_per_sec'] for d in throughput_data])
        max_batch = max([d['batch_size'] for d in throughput_data])
        
        metrics = [
            ('Average Latency', f'{avg_latency:.2f} ms/token'),
            ('Average Throughput', f'{avg_throughput:.1f} tokens/sec'),
            ('Peak Throughput', f'{peak_throughput:.1f} tokens/sec'),
            ('Max Batch Size', f'{max_batch}')
        ]
        
        y_start = 0.7
        y_step = 0.2
        
        ax.text(0.5, 0.9, 'Performance Summary', ha='center', fontsize=14, 
               fontweight='bold', color=self.colors['primary'])
        
        for i, (metric, value) in enumerate(metrics):
            y_pos = y_start - i * y_step
            ax.text(0.15 + (i % 2) * 0.4, y_pos, metric, fontsize=11, 
                   fontweight='bold', color=self.colors['text'])
            ax.text(0.15 + (i % 2) * 0.4, y_pos - 0.08, value, fontsize=13, 
                   fontweight='bold', color=self.colors['success'])
    
    def _plot_kv_cache_growth(self, ax):
        """Plot KV cache memory growth."""
        kv_data = self.results['kv_cache_analysis']
        
        seq_lengths = [d['sequence_length'] for d in kv_data]
        kv_cache = [d['kv_cache_estimate_gb'] * 1024 for d in kv_data]
        
        ax.plot(seq_lengths, kv_cache, marker='o', linewidth=3, markersize=8,
               color=self.colors['secondary'], alpha=0.9)
        
        ax.fill_between(seq_lengths, 0, kv_cache, alpha=0.3, color=self.colors['secondary'])
        
        ax.set_xlabel('Sequence Length (tokens)', fontweight='bold')
        ax.set_ylabel('KV Cache Size (MB)', fontweight='bold')
        ax.set_title('KV Cache Growth', fontweight='bold', pad=10)
        ax.grid(True, alpha=0.3, linestyle='--')
    
    def _plot_memory_breakdown(self, ax):
        """Plot memory breakdown by sequence length."""
        kv_data = self.results['kv_cache_analysis']
        
        seq_lengths = [str(d['sequence_length']) for d in kv_data]
        model_mem = [d['memory_before_gb'] for d in kv_data]
        kv_mem = [d['kv_cache_estimate_gb'] for d in kv_data]
        
        x = np.arange(len(seq_lengths))
        width = 0.6
        
        p1 = ax.bar(x, model_mem, width, label='Model Weights', 
                   color=self.colors['primary'], alpha=0.8)
        p2 = ax.bar(x, kv_mem, width, bottom=model_mem, label='KV Cache',
                   color=self.colors['accent'], alpha=0.8)
        
        ax.set_xlabel('Sequence Length (tokens)', fontweight='bold')
        ax.set_ylabel('Memory (GB)', fontweight='bold')
        ax.set_title('Memory Breakdown', fontweight='bold', pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(seq_lengths)
        ax.legend(framealpha=0.9)
        ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    def _plot_batch_optimization(self, ax):
        """Plot batch size optimization results."""
        batch_data = [d for d in self.results['batch_optimization'] if d['success']]
        
        batch_sizes = [d['batch_size'] for d in batch_data]
        throughputs = [d['throughput_tokens_per_sec'] for d in batch_data]
        
        colors_gradient = plt.cm.viridis(np.linspace(0.3, 0.9, len(batch_sizes)))
        
        bars = ax.bar(range(len(batch_sizes)), throughputs, 
                     color=colors_gradient, edgecolor='white', linewidth=1.5, alpha=0.9)
        
        optimal_idx = throughputs.index(max(throughputs))
        bars[optimal_idx].set_edgecolor(self.colors['success'])
        bars[optimal_idx].set_linewidth(3)
        
        for i, (bar, val) in enumerate(zip(bars, throughputs)):
            ax.text(i, val + 10, f'{val:.0f}', ha='center', va='bottom', 
                   fontweight='bold', fontsize=9)
        
        ax.set_xlabel('Batch Size', fontweight='bold')
        ax.set_ylabel('Throughput (tokens/sec)', fontweight='bold')
        ax.set_title('Optimal Batch Size Discovery', fontweight='bold', pad=10)
        ax.set_xticks(range(len(batch_sizes)))
        ax.set_xticklabels(batch_sizes)
        ax.grid(True, alpha=0.3, axis='y', linestyle='--')
        
        ax.text(optimal_idx, max(throughputs) + 30, 'OPTIMAL', 
               ha='center', fontweight='bold', color=self.colors['success'], fontsize=10)
    
    def _plot_performance_memory_tradeoff(self, ax):
        """Plot performance vs memory tradeoff."""
        throughput_data = [d for d in self.results['throughput_tests'] if d['success']]
        kv_data = self.results['kv_cache_analysis']
        
        batch_sizes = [d['batch_size'] for d in throughput_data]
        throughputs = [d['throughput_tokens_per_sec'] for d in throughput_data]
        
        seq_lengths = [d['sequence_length'] for d in kv_data]
        tps = [d['tokens_per_second'] for d in kv_data]
        mem = [d['memory_peak_gb'] for d in kv_data]
        
        scatter = ax.scatter(mem, tps, s=[100 + 20*sl/max(seq_lengths) for sl in seq_lengths],
                           c=seq_lengths, cmap='plasma', alpha=0.7, edgecolors='white', linewidth=2)
        
        for i, sl in enumerate(seq_lengths):
            ax.annotate(f'{sl}', (mem[i], tps[i]), xytext=(5, 5), 
                       textcoords='offset points', fontsize=8, fontweight='bold')
        
        ax.set_xlabel('Peak Memory Usage (GB)', fontweight='bold')
        ax.set_ylabel('Throughput (tokens/sec)', fontweight='bold')
        ax.set_title('Performance vs Memory Tradeoff', fontweight='bold', pad=10)
        ax.grid(True, alpha=0.3, linestyle='--')
        
        cbar = plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Sequence Length', rotation=270, labelpad=15, fontweight='bold')


def main():
    """Generate all visualizations."""
    print("=" * 60)
    print("Generating Phase 3 Visualizations")
    print("=" * 60 + "\n")
    
    Path("../results").mkdir(parents=True, exist_ok=True)
    
    visualizer = InferenceVisualizer()
    
    print("Creating latency and throughput dashboard...")
    visualizer.create_latency_throughput_dashboard()
    
    print("Creating memory and optimization dashboard...")
    visualizer.create_memory_optimization_dashboard()
    
    print("\n" + "=" * 60)
    print("Visualizations complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()