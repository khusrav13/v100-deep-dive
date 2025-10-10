"""
Download and verify Gemma 3 1B model for V100 benchmarking.
Converts native BF16 weights to FP16 for optimal V100 performance.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from pathlib import Path


def check_gpu():
    """Verify CUDA availability and GPU properties."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available")
    
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    
    print(f"GPU: {gpu_name} | VRAM: {gpu_memory:.1f}GB | CUDA: {torch.version.cuda}")
    
    return gpu_name, gpu_memory


def download_model(model_name="unsloth/gemma-3-1b-it", cache_dir="./models"):
    """
    Download Gemma 3 1B model and convert to FP16.
    
    Args:
        model_name: HuggingFace model identifier
        cache_dir: Local directory to cache model files
    
    Returns:
        model: Loaded model in FP16
        tokenizer: Loaded tokenizer
    """
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"Downloading {model_name}...")
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=cache_dir,
        trust_remote_code=True
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        cache_dir=cache_dir,
        device_map="cuda",
        trust_remote_code=True
    )
    
    print(f"Loaded: {model.dtype} on {model.device}")
    
    return model, tokenizer


def verify_model(model, tokenizer):
    """Run basic inference test to verify model functionality."""
    test_prompt = "The capital of France is"
    inputs = tokenizer(test_prompt, return_tensors="pt").to("cuda")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=10,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"Test: '{test_prompt}' -> '{response}'")


def get_model_stats(model):
    """Calculate and display model statistics."""
    total_params = sum(p.numel() for p in model.parameters())
    param_memory_gb = total_params * 2 / (1024**3)
    
    torch.cuda.empty_cache()
    allocated_memory_gb = torch.cuda.memory_allocated() / (1024**3)
    
    print(f"Parameters: {total_params/1e9:.2f}B | "
          f"Weights: {param_memory_gb:.2f}GB | "
          f"Total allocated: {allocated_memory_gb:.2f}GB")
    
    return {
        "total_params": total_params,
        "param_memory_gb": param_memory_gb,
        "allocated_memory_gb": allocated_memory_gb
    }


def main():
    """Main execution function."""
    print("=" * 60)
    print("Gemma 3 1B Download and Verification")
    print("=" * 60)
    
    check_gpu()
    model, tokenizer = download_model()
    verify_model(model, tokenizer)
    stats = get_model_stats(model)
    
    print("=" * 60)
    print("Download complete. Model ready for benchmarking.")
    print("=" * 60)
    
    return model, tokenizer, stats


if __name__ == "__main__":
    model, tokenizer, stats = main()