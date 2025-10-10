#!/usr/bin/env python3

import torch
import numpy as np
import time
import json
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

@dataclass
class PrecisionSpec:
    name: str
    bits: int
    exp_bits: int
    mant_bits: int
    hardware_support: str
    theoretical_speedup: float

class RealQuantizationTester:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.specs = {
            "fp32": PrecisionSpec("FP32", 32, 8, 23, "CUDA Cores", 1.0),
            "fp16": PrecisionSpec("FP16", 16, 5, 10, "Tensor Cores", 2.0),
            "bf16": PrecisionSpec("BF16", 16, 8, 7, "None (FP32 fallback)", 0.0),
            "int8": PrecisionSpec("INT8", 8, 0, 8, "Software Only", 0.0),
            "int4": PrecisionSpec("INT4", 4, 0, 4, "Software Only", 0.0)
        }
    
    def warmup_gpu(self):
        for _ in range(10):
            a = torch.randn(1024, 1024, device=self.device)
            b = torch.randn(1024, 1024, device=self.device)
            _ = torch.matmul(a, b)
        torch.cuda.synchronize()
    
    def measure_gemm_performance(self, size: int, dtype, iterations: int = 50) -> Dict:
        a = torch.randn(size, size, device=self.device, dtype=dtype)
        b = torch.randn(size, size, device=self.device, dtype=dtype)
        
        torch.cuda.synchronize()
        start = time.perf_counter()
        
        for _ in range(iterations):
            c = torch.matmul(a, b)
            torch.cuda.synchronize()
        
        end = time.perf_counter()
        
        avg_time = (end - start) / iterations
        flops = 2 * size * size * size
        tflops = (flops / avg_time) / 1e12
        
        return {
            "latency_ms": float(avg_time * 1000),
            "tflops": float(tflops),
            "matrix_size": size
        }
    
    def test_fp32_compute(self, size: int = 4096) -> Dict:
        return self.measure_gemm_performance(size, torch.float32)
    
    def test_fp16_compute(self, size: int = 4096) -> Dict:
        return self.measure_gemm_performance(size, torch.float16)
    
    def test_bf16_compute(self, size: int = 4096) -> Dict:
        try:
            result = self.measure_gemm_performance(size, torch.bfloat16)
            result["fallback_warning"] = "BF16 runs as FP32 on V100"
            return result
        except Exception as e:
            return {
                "error": str(e),
                "latency_ms": float('inf'),
                "tflops": 0.0,
                "matrix_size": size,
                "fallback_warning": "BF16 not supported"
            }
    
    def test_int8_compute(self, size: int = 4096, iterations: int = 50) -> Dict:
        a_fp32 = torch.randn(size, size, device=self.device)
        b_fp32 = torch.randn(size, size, device=self.device)
        
        torch.cuda.synchronize()
        start = time.perf_counter()
        
        for _ in range(iterations):
            scale_a = a_fp32.abs().max() / 127.0
            scale_b = b_fp32.abs().max() / 127.0
            a_int8 = torch.clamp(torch.round(a_fp32 / scale_a), -128, 127)
            b_int8 = torch.clamp(torch.round(b_fp32 / scale_b), -128, 127)
            c_int = torch.matmul(a_int8, b_int8)
            c_fp32 = c_int * (scale_a * scale_b)
            torch.cuda.synchronize()
        
        end = time.perf_counter()
        
        avg_time = (end - start) / iterations
        flops = 2 * size * size * size
        tflops = (flops / avg_time) / 1e12
        
        return {
            "latency_ms": float(avg_time * 1000),
            "tflops": float(tflops),
            "matrix_size": size,
            "warning": "Software quantization overhead included"
        }
    
    def test_int4_compute(self, size: int = 4096, iterations: int = 50) -> Dict:
        a_fp32 = torch.randn(size, size, device=self.device)
        b_fp32 = torch.randn(size, size, device=self.device)
        
        torch.cuda.synchronize()
        start = time.perf_counter()
        
        for _ in range(iterations):
            scale_a = a_fp32.abs().max() / 7.0
            scale_b = b_fp32.abs().max() / 7.0
            a_int4 = torch.clamp(torch.round(a_fp32 / scale_a), -8, 7)
            b_int4 = torch.clamp(torch.round(b_fp32 / scale_b), -8, 7)
            c_int = torch.matmul(a_int4, b_int4)
            c_fp32 = c_int * (scale_a * scale_b)
            torch.cuda.synchronize()
        
        end = time.perf_counter()
        
        avg_time = (end - start) / iterations
        flops = 2 * size * size * size
        tflops = (flops / avg_time) / 1e12
        
        return {
            "latency_ms": float(avg_time * 1000),
            "tflops": float(tflops),
            "matrix_size": size,
            "warning": "Software quantization overhead included"
        }
    
    def compute_precision_loss(self, size: int = 2048) -> Dict:
        torch.manual_seed(42)
        test_matrix = torch.randn(size, size, device=self.device)
        
        results = {}
        
        fp16_matrix = test_matrix.half().float()
        results["fp16"] = self._compute_error_metrics(test_matrix, fp16_matrix)
        
        bf16_matrix = test_matrix.bfloat16().float()
        results["bf16"] = self._compute_error_metrics(test_matrix, bf16_matrix)
        
        scale = test_matrix.abs().max() / 127.0
        int8_matrix = torch.clamp(torch.round(test_matrix / scale), -128, 127) * scale
        results["int8"] = self._compute_error_metrics(test_matrix, int8_matrix)
        
        scale = test_matrix.abs().max() / 7.0
        int4_matrix = torch.clamp(torch.round(test_matrix / scale), -8, 7) * scale
        results["int4"] = self._compute_error_metrics(test_matrix, int4_matrix)
        
        return results
    
    def _compute_error_metrics(self, original: torch.Tensor, quantized: torch.Tensor) -> Dict:
        diff = original - quantized
        mse = torch.mean(diff ** 2).item()
        mae = torch.mean(torch.abs(diff)).item()
        signal_power = torch.var(original).item()
        snr_db = 10 * np.log10(signal_power / (mse + 1e-10))
        rel_error = mae / (torch.mean(torch.abs(original)).item() + 1e-10)
        
        return {
            "mse": float(mse),
            "mae": float(mae),
            "snr_db": float(snr_db),
            "relative_error_pct": float(rel_error * 100)
        }
    
    def run_comprehensive_test(self, matrix_size: int = 4096) -> Dict:
        print("Warming up GPU...")
        self.warmup_gpu()
        
        results = {
            "device_info": {
                "name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
                "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(0))) if torch.cuda.is_available() else "N/A",
                "cuda_version": torch.version.cuda if torch.cuda.is_available() else "N/A"
            },
            "test_config": {
                "matrix_size": matrix_size,
                "device": self.device
            },
            "precision_specs": {k: asdict(v) for k, v in self.specs.items()},
            "compute_performance": {},
            "precision_loss": {}
        }
        
        print(f"\n{'='*60}")
        print("REAL COMPUTE PERFORMANCE TEST")
        print(f"{'='*60}\n")
        
        print("Testing FP32 (baseline)...")
        results["compute_performance"]["fp32"] = self.test_fp32_compute(matrix_size)
        print(f"  FP32: {results['compute_performance']['fp32']['tflops']:.2f} TFLOPS")
        
        print("Testing FP16 (Tensor Cores)...")
        results["compute_performance"]["fp16"] = self.test_fp16_compute(matrix_size)
        print(f"  FP16: {results['compute_performance']['fp16']['tflops']:.2f} TFLOPS")
        
        print("Testing BF16 (FP32 fallback)...")
        results["compute_performance"]["bf16"] = self.test_bf16_compute(matrix_size)
        print(f"  BF16: {results['compute_performance']['bf16']['tflops']:.2f} TFLOPS (NO HW ACCEL)")
        
        print("Testing INT8 (software)...")
        results["compute_performance"]["int8"] = self.test_int8_compute(matrix_size)
        print(f"  INT8: {results['compute_performance']['int8']['tflops']:.2f} TFLOPS")
        
        print("Testing INT4 (software)...")
        results["compute_performance"]["int4"] = self.test_int4_compute(matrix_size)
        print(f"  INT4: {results['compute_performance']['int4']['tflops']:.2f} TFLOPS")
        
        print("\nAnalyzing precision loss...")
        results["precision_loss"] = self.compute_precision_loss()
        
        results["memory_footprint"] = {
            "fp32": matrix_size * matrix_size * 4 / (1024**2),
            "fp16": matrix_size * matrix_size * 2 / (1024**2),
            "bf16": matrix_size * matrix_size * 2 / (1024**2),
            "int8": matrix_size * matrix_size * 1 / (1024**2),
            "int4": matrix_size * matrix_size * 0.5 / (1024**2)
        }
        
        return results
    
    def save_results(self, results: Dict, output_path: str = "../data/quantization_results.json"):
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n{'='*60}")
        print(f"Results saved: {output_path}")
        print(f"{'='*60}")
        
        self._print_summary(results)
    
    def _print_summary(self, results):
        print(f"\n{'='*60}")
        print("V100 QUANTIZATION: HONEST PERFORMANCE ANALYSIS")
        print(f"{'='*60}\n")
        
        perf = results["compute_performance"]
        prec = results["precision_loss"]
        mem = results["memory_footprint"]
        
        fp32_tflops = perf["fp32"]["tflops"]
        
        print(f"{'Precision':<10} {'TFLOPS':<12} {'Speedup':<10} {'SNR (dB)':<12} {'Memory (MB)':<12} {'HW Support'}")
        print("-" * 90)
        
        for dtype in ["fp32", "fp16", "bf16", "int8", "int4"]:
            tflops = perf[dtype]["tflops"]
            speedup = tflops / fp32_tflops
            snr = prec[dtype]["snr_db"] if dtype != "fp32" else float('inf')
            memory = mem[dtype]
            hw_support = results["precision_specs"][dtype]["hardware_support"]
            
            snr_str = f"{snr:.1f}" if snr != float('inf') else "baseline"
            print(f"{dtype.upper():<10} {tflops:<12.2f} {speedup:<10.2f}x {snr_str:<12} {memory:<12.1f} {hw_support}")
        
        print(f"\n{'='*60}")
        print("RECOMMENDATION FOR V100:")
        print(f"{'='*60}")
        print("✓ FP16: Best choice (hardware accelerated, good precision)")
        print("✗ BF16: Avoid (no HW support, slower than FP16)")
        print("◐ INT8: Use for memory-constrained scenarios (software overhead)")
        print("◐ INT4: Maximum compression (significant quality loss)")
        print(f"{'='*60}\n")

if __name__ == "__main__":
    tester = RealQuantizationTester()
    results = tester.run_comprehensive_test(matrix_size=4096)
    tester.save_results(results)