"""WebUI helpers package.

Exports resolve lazily (PEP 562) so the pure-Python modules — tco_engine, mem_guard, model_info,
cloud_pricing, vllm_reference — import without torch/pynvml. That keeps the TCO engine testable
in CI on a CPU-only runner; the Streamlit app still does `from helpers import ...` unchanged.
"""
from importlib import import_module

_EXPORTS = {
    "BenchmarkMetrics": "benchmark_utils",
    "benchmark_model_inference": "benchmark_utils",
    "LLMInference": "llm_inference",
    "benchmark_llm": "llm_inference",
    "VisionModelInference": "vision_inference",
    "benchmark_vision_model": "vision_inference",
    "HPCBenchmark": "hpc_compute",
    "benchmark_hpc": "hpc_compute",
    "MemoryStress": "memory_stress",
    "classify_bottleneck": "bottleneck_analyzer",
    "get_gpu_stats": "bottleneck_analyzer",
    "bottleneck_badge_html": "bottleneck_analyzer",
    "BOTTLENECK_COLORS": "bottleneck_analyzer",
    "derive_business_output": "business_metrics",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    mod = _EXPORTS.get(name)
    if mod is None:
        raise AttributeError(f"module 'helpers' has no attribute {name!r}")
    value = getattr(import_module(f".{mod}", __name__), name)
    globals()[name] = value
    return value
