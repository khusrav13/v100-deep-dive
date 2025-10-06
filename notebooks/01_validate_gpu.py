#!/usr/bin/env python3
"""
Deep GPU Analysis - Comprehensive V100 Validation
Tests: Compute, Memory, Bandwidth, Precision, Thermal, Power
"""

import torch
import pynvml
import json
from datetime import datetime
import time
import numpy as np

def get_cuda_info():
    """Get CUDA environment details"""
    info = {
        'cuda_available': torch.cuda.is_available(),
        'cuda_version': torch.version.cuda,
        'pytorch_version': torch.__version__,
        'cudnn_version': torch.backends.cudnn.version(),
        'device_count': torch.cuda.device_count()
    }
    
    if info['cuda_available']:
        props = torch.cuda.get_device_properties(0)
        info['device'] = {
            'name': props.name,
            'compute_capability': f"{props.major}.{props.minor}",
            'multiprocessors': props.multi_processor_count,
            'cuda_cores': props.multi_processor_count * 64,
            'total_memory_gb': round(props.total_memory / 1024**3, 2)
        }
        
        try:
            info['device']['max_threads_per_block'] = props.max_threads_per_block
            info['device']['max_threads_per_multiprocessor'] = props.max_threads_per_multi_processor
            info['device']['memory_clock_rate_khz'] = props.memory_clock_rate
            info['device']['memory_bus_width_bits'] = props.memory_bus_width
        except AttributeError:
            pass
    
    return info

def get_gpu_state():
    """Get current GPU state metrics"""
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    
    memory_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
    
    state = {
        'memory': {
            'total_gb': round(memory_info.total / 1024**3, 2),
            'used_gb': round(memory_info.used / 1024**3, 2),
            'free_gb': round(memory_info.free / 1024**3, 2),
            'used_percent': round((memory_info.used / memory_info.total) * 100, 2)
        },
        'temperature_c': pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU),
        'power_usage_w': round(pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0, 2),
        'power_limit_w': round(pynvml.nvmlDeviceGetPowerManagementLimit(handle) / 1000.0, 2)
    }
    
    try:
        state['clocks'] = {
            'graphics_mhz': pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_GRAPHICS),
            'sm_mhz': pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM),
            'memory_mhz': pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)
        }
        
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        state['utilization'] = {
            'gpu_percent': util.gpu,
            'memory_percent': util.memory
        }
    except:
        pass
    
    pynvml.nvmlShutdown()
    state['power_used_percent'] = round((state['power_usage_w'] / state['power_limit_w']) * 100, 2)
    
    return state

def benchmark_matmul(dtype, size, iterations=100):
    """Benchmark matrix multiplication"""
    device = torch.device('cuda:0')
    dtype_torch = {'fp32': torch.float32, 'fp16': torch.float16, 'bf16': torch.bfloat16}[dtype]
    
    a = torch.randn(size, size, dtype=dtype_torch, device=device)
    b = torch.randn(size, size, dtype=dtype_torch, device=device)
    
    # Warmup
    for _ in range(10):
        c = torch.matmul(a, b)
    torch.cuda.synchronize()
    
    # Benchmark
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    
    start.record()
    for _ in range(iterations):
        c = torch.matmul(a, b)
    end.record()
    torch.cuda.synchronize()
    
    elapsed_ms = start.elapsed_time(end)
    avg_time_ms = elapsed_ms / iterations
    operations = 2 * size**3
    tflops = operations / (avg_time_ms * 1e-3) / 1e12
    
    return {
        'dtype': dtype,
        'matrix_size': size,
        'avg_time_ms': round(avg_time_ms, 4),
        'tflops': round(tflops, 2),
        'gflops': round(tflops * 1000, 2)
    }

def benchmark_compute_suite():
    """Run comprehensive compute benchmarks"""
    print("Running compute benchmarks...")
    
    results = {}
    
    # Test different precisions
    for dtype in ['fp32', 'fp16']:
        results[dtype] = {}
        for size in [512, 1024, 2048, 4096]:
            print(f"  Testing {dtype} @ {size}x{size}...")
            results[dtype][f'size_{size}'] = benchmark_matmul(dtype, size, iterations=50)
    
    # Calculate best performance for each dtype
    results['peak'] = {
        'fp32_tflops': max([v['tflops'] for v in results['fp32'].values()]),
        'fp16_tflops': max([v['tflops'] for v in results['fp16'].values()]),
    }
    results['peak']['speedup'] = round(results['peak']['fp16_tflops'] / results['peak']['fp32_tflops'], 2)
    
    return results

def benchmark_memory_bandwidth():
    """Test memory bandwidth"""
    print("Running memory bandwidth test...")
    device = torch.device('cuda:0')
    
    results = {}
    
    for size_mb in [128, 512, 1024, 2048]:
        elements = (size_mb * 1024 * 1024) // 4
        a = torch.randn(elements, dtype=torch.float32, device=device)
        b = torch.randn(elements, dtype=torch.float32, device=device)
        
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        
        iterations = 20
        start.record()
        for _ in range(iterations):
            c = a + b
        end.record()
        torch.cuda.synchronize()
        
        elapsed_ms = start.elapsed_time(end)
        bytes_transferred = elements * 4 * 3 * iterations
        bandwidth_gbs = (bytes_transferred / 1e9) / (elapsed_ms / 1000)
        
        results[f'{size_mb}mb'] = {
            'size_mb': size_mb,
            'bandwidth_gbs': round(bandwidth_gbs, 2)
        }
    
    peak_bandwidth = max([v['bandwidth_gbs'] for v in results.values()])
    results['peak'] = {
        'measured_gbs': peak_bandwidth,
        'theoretical_gbs': 900,
        'efficiency_percent': round((peak_bandwidth / 900) * 100, 2)
    }
    
    return results

def benchmark_mixed_precision():
    """Simulate mixed precision training"""
    print("Running mixed precision benchmark...")
    device = torch.device('cuda:0')
    size = 2048
    iterations = 50
    
    # FP16 with FP32 accumulation (typical mixed precision)
    model = torch.randn(size, size, dtype=torch.float16, device=device, requires_grad=True)
    input_data = torch.randn(size, size, dtype=torch.float16, device=device)
    
    torch.cuda.synchronize()
    start = time.time()
    
    for _ in range(iterations):
        output = torch.matmul(model, input_data)
        loss = output.float().sum()
        loss.backward()
        model.grad = None
    
    torch.cuda.synchronize()
    elapsed = time.time() - start
    
    return {
        'iterations': iterations,
        'total_time_s': round(elapsed, 3),
        'avg_time_ms': round((elapsed / iterations) * 1000, 2),
        'iterations_per_sec': round(iterations / elapsed, 2)
    }

def monitor_thermal_under_load():
    """Monitor temperature and power during sustained load"""
    print("Running thermal monitoring (30 seconds load)...")
    device = torch.device('cuda:0')
    size = 4096
    
    a = torch.randn(size, size, dtype=torch.float16, device=device)
    b = torch.randn(size, size, dtype=torch.float16, device=device)
    
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    
    temps = []
    powers = []
    clocks = []
    
    start_time = time.time()
    while time.time() - start_time < 30:
        # Generate load
        for _ in range(10):
            c = torch.matmul(a, b)
        torch.cuda.synchronize()
        
        # Record metrics
        temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
        power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
        clock = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)
        
        temps.append(temp)
        powers.append(power)
        clocks.append(clock)
        
        time.sleep(0.5)
    
    pynvml.nvmlShutdown()
    
    return {
        'temperature': {
            'min_c': int(np.min(temps)),
            'max_c': int(np.max(temps)),
            'avg_c': round(np.mean(temps), 1),
            'samples': temps
        },
        'power': {
            'min_w': round(np.min(powers), 1),
            'max_w': round(np.max(powers), 1),
            'avg_w': round(np.mean(powers), 1),
            'samples': powers
        },
        'clock': {
            'min_mhz': int(np.min(clocks)),
            'max_mhz': int(np.max(clocks)),
            'avg_mhz': int(np.mean(clocks))
        }
    }

def main():
    print("V100 Deep Analysis Starting...")
    print()
    
    report = {
        'timestamp': datetime.now().isoformat(),
        'cuda_info': get_cuda_info(),
        'initial_state': get_gpu_state(),
    }
    
    report['compute_performance'] = benchmark_compute_suite()
    report['memory_bandwidth'] = benchmark_memory_bandwidth()
    report['mixed_precision'] = benchmark_mixed_precision()
    report['thermal_analysis'] = monitor_thermal_under_load()
    report['final_state'] = get_gpu_state()
    
    with open('/workspace/results/deep_validation.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    print()
    print("Deep analysis complete")
    print(f"Results saved: /workspace/results/deep_validation.json")
    print()
    print("Key Metrics:")
    print(f"  FP32 Peak: {report['compute_performance']['peak']['fp32_tflops']} TFLOPS")
    print(f"  FP16 Peak: {report['compute_performance']['peak']['fp16_tflops']} TFLOPS")
    print(f"  Memory BW: {report['memory_bandwidth']['peak']['measured_gbs']} GB/s ({report['memory_bandwidth']['peak']['efficiency_percent']}% efficient)")
    print(f"  Temp Range: {report['thermal_analysis']['temperature']['min_c']}-{report['thermal_analysis']['temperature']['max_c']}°C")

if __name__ == "__main__":
    main()