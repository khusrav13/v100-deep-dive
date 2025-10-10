"""
Phase 3: Real LLM Inference Benchmarks
Tests Gemma 3 1B on V100 for latency, throughput, batch optimization, and KV cache analysis.
"""

import torch
import time
import json
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from datetime import datetime
import gc


class MemoryTracker:
    """Track GPU memory usage during inference."""
    
    @staticmethod
    def get_memory_stats():
        """Return current GPU memory statistics in GB."""
        return {
            "allocated_gb": torch.cuda.memory_allocated() / (1024**3),
            "reserved_gb": torch.cuda.memory_reserved() / (1024**3),
            "max_allocated_gb": torch.cuda.max_memory_allocated() / (1024**3)
        }
    
    @staticmethod
    def reset():
        """Reset memory statistics."""
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        gc.collect()


class PromptGenerator:
    """Generate synthetic prompts with controlled token lengths."""
    
    @staticmethod
    def create_prompt(target_tokens, tokenizer):
        """
        Create a prompt with approximately target_tokens length.
        
        Args:
            target_tokens: Desired prompt length in tokens
            tokenizer: Tokenizer to verify length
        
        Returns:
            str: Generated prompt
        """
        base = "Write a detailed analysis about "
        filler = "the importance of artificial intelligence and machine learning in modern technology "
        
        prompt = base
        while len(tokenizer.encode(prompt)) < target_tokens:
            prompt += filler
        
        return prompt[:len(prompt) - (len(tokenizer.encode(prompt)) - target_tokens) * 10]
    
    @staticmethod
    def get_test_prompts(tokenizer, lengths=[32, 128, 512, 1024]):
        """Generate test prompts of various lengths."""
        prompts = []
        for length in lengths:
            prompt = PromptGenerator.create_prompt(length, tokenizer)
            actual_length = len(tokenizer.encode(prompt))
            prompts.append({
                "prompt": prompt,
                "target_length": length,
                "actual_length": actual_length
            })
        return prompts


class InferenceBenchmark:
    """Core benchmarking functionality."""
    
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.results = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "model_name": "unsloth/gemma-3-1b-it",
                "gpu": torch.cuda.get_device_name(0),
                "dtype": str(model.dtype)
            },
            "latency_tests": [],
            "throughput_tests": [],
            "kv_cache_analysis": [],
            "batch_optimization": []
        }
    
    def measure_latency(self, prompt, max_new_tokens=100, warmup=True):
        """
        Measure token generation latency.
        
        Returns:
            dict: Latency metrics including TTFT and TPOT
        """
        inputs = self.tokenizer(prompt, return_tensors="pt").to("cuda")
        input_length = inputs.input_ids.shape[1]
        
        if warmup:
            with torch.no_grad():
                _ = self.model.generate(**inputs, max_new_tokens=10, do_sample=False)
        
        MemoryTracker.reset()
        mem_before = MemoryTracker.get_memory_stats()
        
        torch.cuda.synchronize()
        start_time = time.perf_counter()
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
                return_dict_in_generate=True
            )
        
        torch.cuda.synchronize()
        end_time = time.perf_counter()
        
        mem_after = MemoryTracker.get_memory_stats()
        
        output_length = outputs.sequences.shape[1] - input_length
        total_time = end_time - start_time
        
        return {
            "input_tokens": input_length,
            "output_tokens": output_length,
            "total_time": total_time,
            "tokens_per_second": output_length / total_time if total_time > 0 else 0,
            "time_per_token": total_time / output_length if output_length > 0 else 0,
            "memory_before_gb": mem_before["allocated_gb"],
            "memory_after_gb": mem_after["allocated_gb"],
            "memory_peak_gb": mem_after["max_allocated_gb"],
            "kv_cache_estimate_gb": mem_after["max_allocated_gb"] - mem_before["allocated_gb"]
        }
    
    def measure_throughput(self, prompts, batch_size=1, max_new_tokens=50):
        """
        Measure throughput for batched inference.
        
        Returns:
            dict: Throughput metrics
        """
        try:
            batch = prompts[:batch_size]
            inputs = self.tokenizer(batch, return_tensors="pt", padding=True).to("cuda")
            
            MemoryTracker.reset()
            
            torch.cuda.synchronize()
            start_time = time.perf_counter()
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            torch.cuda.synchronize()
            end_time = time.perf_counter()
            
            total_time = end_time - start_time
            total_tokens = (outputs.shape[1] - inputs.input_ids.shape[1]) * batch_size
            
            mem_stats = MemoryTracker.get_memory_stats()
            
            return {
                "batch_size": batch_size,
                "total_tokens_generated": total_tokens,
                "total_time": total_time,
                "throughput_tokens_per_sec": total_tokens / total_time,
                "latency_per_sample": total_time / batch_size,
                "memory_peak_gb": mem_stats["max_allocated_gb"],
                "success": True
            }
        
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                torch.cuda.empty_cache()
                return {
                    "batch_size": batch_size,
                    "success": False,
                    "error": "OOM"
                }
            raise
    
    def run_latency_tests(self, prompt_lengths=[32, 128, 512, 1024], generation_lengths=[50, 100, 200]):
        """Test latency across different prompt and generation lengths."""
        print("Running latency tests...")
        
        for prompt_len in prompt_lengths:
            prompt = PromptGenerator.create_prompt(prompt_len, self.tokenizer)
            
            for gen_len in generation_lengths:
                print(f"  Prompt: {prompt_len} tokens | Generate: {gen_len} tokens")
                
                result = self.measure_latency(prompt, max_new_tokens=gen_len, warmup=True)
                result["prompt_target_length"] = prompt_len
                result["generation_target_length"] = gen_len
                
                self.results["latency_tests"].append(result)
                
                MemoryTracker.reset()
    
    def run_throughput_tests(self, batch_sizes=[1, 2, 4, 8, 16, 32]):
        """Test throughput scaling with batch size."""
        print("Running throughput tests...")
        
        test_prompt = "Explain the concept of machine learning in simple terms."
        prompts = [test_prompt] * max(batch_sizes)
        
        for batch_size in batch_sizes:
            print(f"  Batch size: {batch_size}")
            
            result = self.measure_throughput(prompts, batch_size=batch_size, max_new_tokens=50)
            self.results["throughput_tests"].append(result)
            
            if not result["success"]:
                print(f"    OOM at batch size {batch_size}, stopping throughput tests")
                break
            
            MemoryTracker.reset()
    
    def run_kv_cache_analysis(self, sequence_lengths=[128, 256, 512, 1024, 2048]):
        """Analyze KV cache memory growth with sequence length."""
        print("Running KV cache analysis...")
        
        base_prompt = "Write a comprehensive guide about"
        
        for seq_len in sequence_lengths:
            try:
                prompt = PromptGenerator.create_prompt(32, self.tokenizer)
                
                print(f"  Generating {seq_len} tokens")
                
                result = self.measure_latency(prompt, max_new_tokens=seq_len, warmup=False)
                result["sequence_length"] = seq_len
                
                self.results["kv_cache_analysis"].append(result)
                
                MemoryTracker.reset()
            
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"    OOM at sequence length {seq_len}")
                    torch.cuda.empty_cache()
                    break
                raise
    
    def run_batch_optimization(self, max_batch_size=64):
        """Find optimal batch size for maximum throughput."""
        print("Running batch size optimization...")
        
        test_prompt = "Summarize the key points of artificial intelligence."
        prompts = [test_prompt] * max_batch_size
        
        batch_size = 1
        while batch_size <= max_batch_size:
            print(f"  Testing batch size: {batch_size}")
            
            result = self.measure_throughput(prompts, batch_size=batch_size, max_new_tokens=30)
            self.results["batch_optimization"].append(result)
            
            if not result["success"]:
                print(f"    Maximum batch size found: {batch_size // 2}")
                break
            
            MemoryTracker.reset()
            batch_size *= 2
    
    def save_results(self, output_path="../data/phase3_inference_results.json"):
        """Save benchmark results to JSON file."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        print(f"Results saved to {output_path}")
    
    def print_summary(self):
        """Print summary of key findings."""
        print("\n" + "=" * 60)
        print("BENCHMARK SUMMARY")
        print("=" * 60)
        
        if self.results["latency_tests"]:
            avg_latency = sum(r["time_per_token"] for r in self.results["latency_tests"]) / len(self.results["latency_tests"])
            avg_throughput = sum(r["tokens_per_second"] for r in self.results["latency_tests"]) / len(self.results["latency_tests"])
            print(f"Average latency: {avg_latency*1000:.2f} ms/token")
            print(f"Average throughput: {avg_throughput:.2f} tokens/sec")
        
        if self.results["throughput_tests"]:
            successful_batches = [r for r in self.results["throughput_tests"] if r["success"]]
            if successful_batches:
                max_batch = max(r["batch_size"] for r in successful_batches)
                best_throughput = max(r["throughput_tokens_per_sec"] for r in successful_batches)
                print(f"Max batch size: {max_batch}")
                print(f"Peak throughput: {best_throughput:.2f} tokens/sec")
        
        if self.results["kv_cache_analysis"]:
            max_seq = max(r["sequence_length"] for r in self.results["kv_cache_analysis"])
            max_cache = max(r["kv_cache_estimate_gb"] for r in self.results["kv_cache_analysis"])
            print(f"Max sequence length: {max_seq} tokens")
            print(f"Max KV cache: {max_cache:.2f} GB")
        
        print("=" * 60)


def main():
    """Main execution function."""
    print("=" * 60)
    print("Phase 3: LLM Inference Benchmarking")
    print("=" * 60)
    
    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        "unsloth/gemma-3-1b-it",
        torch_dtype=torch.float16,
        device_map="cuda",
        cache_dir="./models"
    )
    
    tokenizer = AutoTokenizer.from_pretrained(
        "unsloth/gemma-3-1b-it",
        cache_dir="./models"
    )
    
    print(f"Model loaded: {model.dtype} on {model.device}\n")
    
    benchmark = InferenceBenchmark(model, tokenizer)
    
    benchmark.run_latency_tests(
        prompt_lengths=[32, 128, 512, 1024],
        generation_lengths=[50, 100, 200]
    )
    
    benchmark.run_throughput_tests(
        batch_sizes=[1, 2, 4, 8, 16, 32]
    )
    
    benchmark.run_kv_cache_analysis(
        sequence_lengths=[128, 256, 512, 1024, 2048]
    )
    
    benchmark.run_batch_optimization(
        max_batch_size=64
    )
    
    benchmark.save_results()
    benchmark.print_summary()
    
    print("\nPhase 3 complete. Results saved to ../data/phase3_inference_results.json")


if __name__ == "__main__":
    main()