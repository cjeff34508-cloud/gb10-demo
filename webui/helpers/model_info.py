"""
Curated reference for every model and HPC test used in the benchmark scenarios.

Always-available (offline) descriptions: architecture, parameter count, precision
behavior, and what each one stresses on the Dell Pro Max GB10. Keyed by the exact dropdown
strings used in streamlit_app.py; lookup also tolerates the bare name after "/".
"""

# Each entry: {"headline": one-liner, "body": markdown bullets}
MODEL_INFO: dict[str, dict] = {
    # ----------------------------------------------------------------- LLMs
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0": {
        "headline": "1.1B Llama-architecture chat model — the latency floor",
        "body": (
            "- **Architecture:** decoder-only transformer (Llama 2 layout), 22 layers, "
            "grouped-query attention, 2048 hidden.\n"
            "- **Params:** 1.1B · trained on ~3T tokens · chat fine-tuned.\n"
            "- **Footprint:** ~2.2 GB FP16 — fits every precision with room to spare.\n"
            "- **On Dell Pro Max GB10:** memory-trivial; useful for measuring the **framework / TTFT floor** "
            "and warming the GPU. Decode is so light it barely touches the LPDDR5X bandwidth ceiling."
        ),
    },
    "unsloth/Llama-3.2-3B-Instruct": {
        "headline": "Llama 3.2 3B Instruct — the on-device narrator; small but capable",
        "body": (
            "- **Architecture:** decoder-only transformer (Llama 3.2 layout), grouped-query "
            "attention, RoPE, 128K context.\n"
            "- **Params:** 3.2B · instruction-tuned · distilled from the larger Llama 3 models.\n"
            "- **Footprint:** ~6.5 GB BF16 / ~3.5 GB INT8 / ~2 GB FP4 — trivially light on the "
            "128 GB unified pool.\n"
            "- **On Dell Pro Max GB10:** the **base on-device narrator** (runs the talking-point generation at "
            "BF16). Decode is memory-bandwidth bound; far better narration quality than the 1.1B "
            "TinyLlama it replaces while still loading in seconds and leaving the pool wide open.\n"
            "- *Weights via the ungated unsloth re-host of meta-llama/Llama-3.2-3B-Instruct.*"
        ),
    },
    "Qwen/Qwen2.5-7B-Instruct": {
        "headline": "Alibaba Qwen2.5 7B — mid-size multilingual workhorse",
        "body": (
            "- **Architecture:** dense decoder-only transformer, grouped-query attention, "
            "RoPE, up to 128K context (YaRN).\n"
            "- **Params:** 7.6B · strong multilingual, math, and coding.\n"
            "- **Footprint:** ~15 GB FP16 / ~8 GB INT8 / ~4 GB FP4.\n"
            "- **On Dell Pro Max GB10:** comfortable single-user latency target; decode is memory-bandwidth bound, "
            "so FP16→FP4 mainly buys VRAM headroom and a modest speedup on the 273 GB/s pool."
        ),
    },
    "mistralai/Mistral-7B-v0.1": {
        "headline": "Mistral 7B (base) — efficient sliding-window attention",
        "body": (
            "- **Architecture:** decoder-only with **sliding-window attention** (4096) + GQA — "
            "cheaper long-context attention than full attention.\n"
            "- **Params:** 7.2B · base (non-instruct) checkpoint.\n"
            "- **Footprint:** ~14 GB FP16.\n"
            "- **On Dell Pro Max GB10:** a clean 7B reference; pairs well with the 7B Qwen for cross-architecture "
            "throughput comparison at the same parameter scale."
        ),
    },
    "microsoft/Phi-4": {
        "headline": "Microsoft Phi-4 (14B) — reasoning-dense, synthetic-data trained",
        "body": (
            "- **Architecture:** dense decoder-only transformer.\n"
            "- **Params:** 14B · trained heavily on curated + synthetic data for outsized "
            "reasoning per parameter.\n"
            "- **Footprint:** ~28 GB FP16 / ~14 GB INT8.\n"
            "- **On Dell Pro Max GB10:** fits FP16 with ample headroom; good 'smart mid-size' demo where quality "
            "per GB matters more than raw size."
        ),
    },
    "Qwen/Qwen2.5-14B-Instruct": {
        "headline": "Qwen2.5 14B — dense, long-context instruct model",
        "body": (
            "- **Architecture:** dense decoder-only, grouped-query attention, long context.\n"
            "- **Params:** 14.7B.\n"
            "- **Footprint:** ~28 GB FP16 / ~15 GB INT8.\n"
            "- **On Dell Pro Max GB10:** fits FP16; a step up in quality from the 7B class at ~2× the memory and "
            "decode cost."
        ),
    },
    "mistralai/Mixtral-8x7B-Instruct-v0.1": {
        "headline": "Mixtral 8×7B — sparse Mixture-of-Experts (the memory-vs-compute lesson)",
        "body": (
            "- **Architecture:** **sparse MoE** — 8 expert FFNs per layer, top-2 routing. "
            "All experts must be resident in memory, but only 2 run per token.\n"
            "- **Params:** ~46.7B total weights · **~12.9B active** per token.\n"
            "- **Footprint:** ~93 GB FP16 (all experts loaded) — the headline demo of why **VRAM "
            "capacity ≠ compute**. Compute behaves like a ~13B; memory behaves like a 47B.\n"
            "- **On Dell Pro Max GB10:** FP16 is blocked by the memory guard (>100 GB usable); runs at **INT8 "
            "(~51 GB)** or **FP4 (~26 GB)** — a great 'only fits when quantized' talking point."
        ),
    },
    "Qwen/Qwen2.5-32B-Instruct": {
        "headline": "Qwen2.5 32B — largest dense model that fits Dell Pro Max GB10 at FP16",
        "body": (
            "- **Architecture:** dense decoder-only, grouped-query attention.\n"
            "- **Params:** 32.5B.\n"
            "- **Footprint:** ~64 GB FP16 / ~33 GB INT8 — fits the Dell Pro Max GB10's 128 GB unified pool at FP16.\n"
            "- **On Dell Pro Max GB10:** the upper bound for single-device FP16 inference here; decode is firmly "
            "memory-bandwidth bound, so it best showcases the value of the large unified pool."
        ),
    },
    "nvidia/Qwen3-8B-NVFP4": {
        "headline": "NVIDIA Qwen3-8B NVFP4 — native 4-bit Blackwell inference",
        "body": (
            "- **Architecture:** Qwen3 8B decoder, **pre-quantized to NVFP4** with NVIDIA ModelOpt "
            "(weights packed 4-bit, BF16 compute).\n"
            "- **Params:** 8B · ships already quantized — load as-is, no runtime bitsandbytes pass.\n"
            "- **Footprint:** ~5 GB.\n"
            "- **On Dell Pro Max GB10:** the **showcase for Blackwell hardware-accelerated FP4** — only valid at "
            "FP4/NVFP4 precision (loading it as FP16 produces garbage). Demonstrates the 4-bit "
            "memory + throughput win the Dell Pro Max GB10's tensor cores are built for."
        ),
    },

    # ---------------------------------------------------------------- Vision / CNN
    "openai/clip-vit-base-patch32": {
        "headline": "CLIP ViT-B/32 — contrastive image+text encoder",
        "body": (
            "- **Architecture:** Vision Transformer image encoder (32×32 patches) + text encoder, "
            "trained contrastively to a shared embedding space.\n"
            "- **Params:** ~151M.\n"
            "- **On Dell Pro Max GB10:** tiny; the benchmark drives the image tower with synthetic 224×224 batches "
            "to measure encode throughput (images/sec) and how it scales with batch size."
        ),
    },
    "openai/clip-vit-large-patch14": {
        "headline": "CLIP ViT-L/14 — higher-accuracy CLIP, finer patches",
        "body": (
            "- **Architecture:** larger ViT (14×14 patches → more tokens per image) + text encoder.\n"
            "- **Params:** ~428M.\n"
            "- **On Dell Pro Max GB10:** ~3× the encoder compute of ViT-B/32; shows how finer patch size raises "
            "both accuracy and per-image cost at the same resolution."
        ),
    },
    "google/vit-base-patch16-224": {
        "headline": "ViT-B/16 — supervised image classification transformer",
        "body": (
            "- **Architecture:** Vision Transformer, 16×16 patches @224, supervised ImageNet head.\n"
            "- **Params:** ~86M.\n"
            "- **On Dell Pro Max GB10:** classic ViT throughput reference; 16px patches → 196 tokens/image, "
            "heavier than ViT-B/32's 49."
        ),
    },
    "facebook/dino-vits16": {
        "headline": "DINO ViT-S/16 — self-supervised features (no labels)",
        "body": (
            "- **Architecture:** small ViT (16×16 patches) trained with **DINO self-distillation** — "
            "learns strong visual features without labels.\n"
            "- **Params:** ~21M.\n"
            "- **On Dell Pro Max GB10:** the lightest vision model here; useful as the speed/cost floor for the "
            "image pipeline."
        ),
    },
    "microsoft/resnet-50": {
        "headline": "ResNet-50 — the canonical convolutional baseline",
        "body": (
            "- **Architecture:** 50-layer **CNN** with residual blocks (not a transformer).\n"
            "- **Params:** ~25M.\n"
            "- **On Dell Pro Max GB10:** provides the **CNN-vs-Transformer** contrast — convolutions are compute- "
            "and cache-friendly in a different way than attention, so its throughput/precision curve "
            "differs from the ViT/CLIP models."
        ),
    },
    "google/efficientnet-b4": {
        "headline": "EfficientNet-B4 — compound-scaled efficient CNN",
        "body": (
            "- **Architecture:** CNN scaled jointly in depth/width/resolution (compound scaling); "
            "mobile inverted-bottleneck blocks.\n"
            "- **Params:** ~19M.\n"
            "- **On Dell Pro Max GB10:** best accuracy-per-FLOP CNN in the set; pairs with ResNet-50 to show how "
            "architecture efficiency — not just size — moves images/sec."
        ),
    },

    # ---------------------------------------------------------------- HPC / Quant tests
    "MatMul Benchmark": {
        "headline": "Dense GEMM — peak compute (TFLOPS)",
        "body": (
            "- **What it is:** large square matrix multiply (n×n · n×n).\n"
            "- **Bound by:** **GPU compute** — O(n³) math vs O(n²) memory, so it saturates the tensor "
            "cores rather than the memory bus.\n"
            "- **Reports:** sustained TFLOPS. Scales strongly with precision — BF16/FP16 tensor cores "
            "vastly outrun FP32, and FP4 outruns those again on Blackwell.\n"
            "- **On Dell Pro Max GB10:** the headline number for the chip's math throughput."
        ),
    },
    "Bandwidth Test": {
        "headline": "Streaming elementwise — memory bandwidth (GB/s)",
        "body": (
            "- **What it is:** read-modify-write passes over a multi-GB tensor (×2, +1, sqrt).\n"
            "- **Bound by:** **memory bandwidth** — almost no math per byte.\n"
            "- **Reports:** effective GB/s against the Dell Pro Max GB10's ~273 GB/s LPDDR5X ceiling.\n"
            "- **On Dell Pro Max GB10:** directly measures the unified-memory bandwidth that gates LLM decode."
        ),
    },
    "LOB Bandwidth": {
        "headline": "Limit Order Book — irregular scatter/gather (FinTech)",
        "body": (
            "- **What it is:** simulates market-data access — gather random price levels → compute "
            "best-bid/offer spread → scatter-add updates back.\n"
            "- **Bound by:** **memory bandwidth + latency** under a random (non-streaming) access pattern.\n"
            "- **Reports:** effective GB/s, plus a gather/compute/scatter phase breakdown.\n"
            "- **On Dell Pro Max GB10:** models real exchange/HFT data movement, where access is irregular rather "
            "than nicely sequential."
        ),
    },
    "Reduction Ops": {
        "headline": "Vector reductions — bandwidth-bound aggregation",
        "body": (
            "- **What it is:** sum / max / mean / std over a very large vector.\n"
            "- **Bound by:** **memory bandwidth** — each element is read once, output is a scalar.\n"
            "- **On Dell Pro Max GB10:** complements the Bandwidth Test with a reduction access pattern."
        ),
    },
    "Fill Memory (60%)": {
        "headline": "High-occupancy fill — capacity + sustained bandwidth",
        "body": (
            "- **What it is:** allocates ~60% of VRAM then runs sustained ops on it.\n"
            "- **Bound by:** **memory capacity and bandwidth at high occupancy** (where caching helps least).\n"
            "- **On Dell Pro Max GB10:** shows the chip holds bandwidth even when the 128 GB pool is heavily filled."
        ),
    },
    "Dual Model Serving": {
        "headline": "Two concurrent model tensors — multi-tenant memory",
        "body": (
            "- **What it is:** loads two model-sized tensors and runs them on separate **CUDA streams**.\n"
            "- **Bound by:** **memory capacity + concurrency** — can the unified pool host multiple "
            "models at once, and do they overlap?\n"
            "- **On Dell Pro Max GB10:** the multi-tenant / co-location story for the large unified memory."
        ),
    },
    "Black-Scholes Options": {
        "headline": "Vectorized option pricing — compute-heavy quant finance",
        "body": (
            "- **What it is:** Black-Scholes call/put pricing over millions of contracts using "
            "log / exp / erf / sqrt.\n"
            "- **Bound by:** **GPU compute** — transcendental math dominates (memory is a smaller factor).\n"
            "- **Reports:** millions of options/sec and GFLOPS.\n"
            "- **On Dell Pro Max GB10:** a real derivatives-pricing workload, not a synthetic stub."
        ),
    },
    "Monte Carlo VaR": {
        "headline": "Monte Carlo Value-at-Risk — risk simulation",
        "body": (
            "- **What it is:** simulate ~1M geometric-Brownian-motion portfolio paths over a 10-day "
            "horizon, then take the 99th-percentile loss.\n"
            "- **Bound by:** **memory bandwidth** — generating and reducing a huge random shock tensor "
            "dominates.\n"
            "- **Reports:** millions of paths/sec and the VaR estimate.\n"
            "- **On Dell Pro Max GB10:** a representative bank/treasury risk workload that leans on the large pool."
        ),
    },
}


# Precision a model is released in / designed for, with a one-line rationale.
# (label, note) — used in the on-device talking points and the Settings card.
DESIGNED_PRECISION: dict[str, tuple[str, str]] = {
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0": ("BF16", "trained in BF16; tiny enough to run any precision well"),
    "unsloth/Llama-3.2-3B-Instruct":      ("BF16", "released in BF16; the on-device narrator runs it at BF16 for quality"),
    "Qwen/Qwen2.5-7B-Instruct":           ("BF16", "released in BF16; INT8/FP4 trade a little quality for memory"),
    "mistralai/Mistral-7B-v0.1":          ("BF16", "released in BF16"),
    "microsoft/Phi-4":                    ("BF16", "released in BF16"),
    "Qwen/Qwen2.5-14B-Instruct":          ("BF16", "released in BF16"),
    "mistralai/Mixtral-8x7B-Instruct-v0.1": ("BF16", "BF16-native MoE — on Dell Pro Max GB10 it only fits at INT8 or FP4"),
    "Qwen/Qwen2.5-32B-Instruct":          ("BF16", "BF16-native; fits FP16 within Dell Pro Max GB10's 128 GB pool"),
    "nvidia/Qwen3-8B-NVFP4":              ("NVFP4", "pre-quantized 4-bit for Blackwell FP4 — only valid at FP4/NVFP4"),
    # Vision / CNN (informational; these don't self-narrate)
    "openai/clip-vit-base-patch32":  ("FP16", "FP16/BF16 is the sweet spot; INT8 for max image throughput"),
    "openai/clip-vit-large-patch14": ("FP16", "FP16/BF16 sweet spot"),
    "google/vit-base-patch16-224":   ("FP16", "FP16/BF16 sweet spot"),
    "facebook/dino-vits16":          ("FP16", "FP16/BF16 sweet spot"),
    "microsoft/resnet-50":           ("FP16", "FP16/BF16; INT8 common for CNN deployment"),
    "google/efficientnet-b4":        ("FP16", "FP16/BF16; INT8 common for edge CNN deployment"),
}


def designed_precision(name: str) -> tuple[str | None, str]:
    """Return (precision_label, rationale) the model is designed for, or (None, '')."""
    if not name:
        return None, ""
    if name in DESIGNED_PRECISION:
        return DESIGNED_PRECISION[name]
    bare = name.split("/")[-1].lower()
    for key, val in DESIGNED_PRECISION.items():
        if key.split("/")[-1].lower() == bare:
            return val
    return None, ""


# Precisions delivered by on-the-fly quantization (bitsandbytes / packed 4-bit).
# These stay available on standard checkpoints — they are NOT an incompatibility.
QUANT_PRECISIONS = frozenset({"INT8", "FP4", "NVFP4"})


def precision_compatible(model_name: str, precision: str) -> tuple[bool, str]:
    """Whether a precision can actually run on this model's checkpoint.

    Returns (ok, reason). Quantization (INT8/FP4/NVFP4) on a standard model stays
    available. The hard incompatibility today is a **pre-quantized NVFP4
    checkpoint**, whose packed 4-bit weights only load at FP4/NVFP4 — loading it
    as FP16/FP32/BF16/INT8 produces shape mismatches / garbage, so we mark it
    Not Compatible rather than silently switching precision and running.
    """
    name = (model_name or "").upper()
    # Decide from the checkpoint's own config, not its name. A filename test
    # calls `*-w4a16` (int4) "not NVFP4" and happily offers it at BF16, and
    # calls a renamed directory NVFP4 when it is not. The name is kept only as
    # a fallback for a checkpoint that is not on disk to be inspected.
    _pq_m, _pq_f = checkpoint_quant_fingerprint(model_name)
    prequant_nvfp4 = (
        (_pq_f or "").startswith("nvfp4")
        or (_pq_m is None and ("NVFP4" in name or "NVF4" in name))
    )
    if prequant_nvfp4 and precision.upper() not in ("FP4", "NVFP4"):
        return False, "pre-quantized NVFP4 checkpoint — only runs at FP4/NVFP4"

    # A checkpoint whose quantization method transformers does not implement is
    # WORSE than one that fails: transformers prints "Unknown quantization type
    # ... we will skip the quantization", reinterprets the packed weights as
    # BF16, reports a SUCCESSFUL load, and then generates garbage. Measured
    # 2026-11-05 on nvidia/Gemma-4-26B-A4B-NVFP4 — loaded "fine" at 48.07 GiB and
    # produced '0-1 way/radius housing t[i deる'. A benchmark would have recorded
    # a throughput number from a broken model, which is the one outcome this
    # suite must never produce. Refuse before loading.
    _qm, _qf = checkpoint_quant_fingerprint(model_name)
    if _qm and (_qm, _qf) not in _HF_SUPPORTED_QUANT:
        _what = f"'{_qm}'" + (f" (format '{_qf}')" if _qf else "")
        return False, (
            f"checkpoint is quantized with {_what}, which transformers "
            f"{_tf_version()} cannot honour correctly on this stack — it loads "
            f"and reports success, then generates garbage. This model runs "
            f"correctly under vLLM (which is how the sibling projects serve it), "
            f"not through the HF benchmark path."
        )
    return True, ""


# Quantization methods the installed transformers can actually honour. Anything
# else is refused above rather than silently mis-loaded. 'fp8' and
# 'compressed-tensors' are implemented; NVIDIA ModelOpt ('modelopt',
# 'modelopt_mixed') is not, as of transformers 5.5.4.
# Pre-quantized formats VERIFIED to load AND generate coherently on this box's
# HF stack. The list is short because it is empirical, not aspirational:
# transformers advertises ~20 quantizers, but on this aarch64/sm_121 stack only
# compressed-tensors actually produces correct output. Measured 2026-11-05, each
# "load succeeded" followed by a real generation:
#
#   compressed-tensors  Qwen3-8B-NVFP4  -> 'How about: "Hello, how are you?"'  OK
#   fp8 (block)         Qwen3.6-35B-A3B -> 'upift如无一言stluanncno源halt'     GARBAGE
#   fp8 (block)         Qwen3.8-27B     -> '守则ächendblلابymmarius踵alaus'    GARBAGE
#   modelopt            Gemma-4-26B-A4B -> '0-1 way/radius housing t[i de'    GARBAGE
#   modelopt            Nemotron-3-Super/Lightning                            RAISES
#
# The garbage cases all report a SUCCESSFUL load, so a benchmark would record
# throughput for a broken model. That is the one result this suite must never
# produce, so anything not on this list is refused before loading. All of them
# serve correctly under vLLM — which is the point, not a workaround.
# (quant_method, format) pairs. The FORMAT half is load-bearing: the method
# `compressed-tensors` covers both the NVFP4 packing that works and the int4
# packing that does not, so a guard keyed on the method alone waves the garbage
# case straight through to a benchmark number.
#   compressed-tensors / nvfp4-pack-quantized  -> coherent (nvidia/Qwen3-8B-NVFP4)
#   compressed-tensors / pack-quantized (int4) -> GARBAGE, loads "successfully"
_HF_SUPPORTED_QUANT = {
    ("compressed-tensors", "nvfp4-pack-quantized"),
}


def _tf_version() -> str:
    try:
        import transformers
        return transformers.__version__
    except Exception:
        return "(unknown)"


def checkpoint_quant_fingerprint(model_name: str) -> tuple[str | None, str | None]:
    """`(quant_method, format)` declared by a local checkpoint's config.json.

    Both halves are needed to decide whether this HF stack can run a checkpoint.
    `compressed-tensors` is the method for BOTH the NVFP4 packing that works and
    the int4 `pack-quantized` packing that loads successfully and then emits
    garbage, so the format is what separates them. Returns (None, None) when the
    checkpoint is not on disk or declares no quantization.

    Reads the file directly rather than via AutoConfig: this runs inside the
    pre-load guard, so it must be cheap and must not import the model's remote
    code.
    """
    import json
    from pathlib import Path

    def _read(cfg_path) -> tuple[str | None, str | None] | None:
        """(method, format) for one config.json, or None if it is unreadable."""
        try:
            c = json.loads(cfg_path.read_text())
        except Exception:
            return None
        q = (c.get("quantization_config")
             or (c.get("text_config") or {}).get("quantization_config"))
        if not q:
            return (None, None)
        return (q.get("quant_method"), q.get("format"))

    # Accept a direct checkpoint path as well as an HF id: callers (and test
    # harnesses) legitimately hold either, and silently returning None for a path
    # routed a compressed-tensors checkpoint down the bitsandbytes branch.
    _direct = Path(model_name or "")
    if _direct.is_dir() and (_direct / "config.json").exists():
        return _read(_direct / "config.json") or (None, None)

    slug = (model_name or "").replace("/", "--")
    base = Path(__file__).resolve().parents[2] / "models"   # <repo>/models
    for sub in ("llm-models", "vlm-models", "narrator-models", "cnn-models"):
        cfg = base / sub / slug / "config.json"
        if not cfg.exists():
            continue
        got = _read(cfg)
        # One malformed config must not abort the search and report the
        # checkpoint as unquantized — that fails OPEN, which is the direction
        # this guard exists to prevent.
        if got is not None:
            return got
    return (None, None)


def checkpoint_quant_method(model_name: str) -> str | None:
    """`quant_method` alone, for callers that only route on the method."""
    return checkpoint_quant_fingerprint(model_name)[0]


def lookup_model_info(name: str) -> dict | None:
    """Find the curated entry for a model/test name, tolerating org-prefix forms."""
    if not name:
        return None
    if name in MODEL_INFO:
        return MODEL_INFO[name]
    # try bare name after "/"
    bare = name.split("/")[-1]
    for key, val in MODEL_INFO.items():
        if key.split("/")[-1].lower() == bare.lower():
            return val
    # case-insensitive exact
    low = name.lower()
    for key, val in MODEL_INFO.items():
        if key.lower() == low:
            return val
    return None

# --- 2026 catalog additions (C2, 2026-11-05). Architecture figures read from
# each checkpoint's own config.json; footprints measured on this box.
MODEL_INFO['nvidia/Gemma-4-26B-A4B-NVFP4'] = {
    "headline": 'Google Gemma 4 26B-A4B (NVFP4) — small sparse MoE',
    "body": '- **Architecture:** sparse MoE decoder, 30 layers, 128 experts, 4B active per token. Hybrid attention: only **5 of 30 layers are full attention** (25 are sliding-window, window 1024).\n- **Params:** 26B total / **4B active** · 256K context.\n- **Footprint:** ~18.8 GB on disk (NVFP4, measured) · KV 20.0 KiB/token at fp8.\n- **On Dell Pro Max GB10:** the small-MoE control. A community report measures 52 tok/s on GB10 via vLLM at ~16.5 GB of model memory, and calls the 31B dense variant the worse trade.',
}
MODEL_INFO['Qwen/Qwen3.8-27B-FP8'] = {
    "headline": 'Alibaba Qwen3.8 27B (FP8) — dense-at-FP8 control',
    "body": '- **Architecture:** dense decoder, 64 layers, GQA with 4 KV heads and head_dim 256. Hybrid attention: **16 of 64 layers are full attention** (48 are linear attention).\n- **Params:** 27B dense · 262K native context, extensible to ~1M.\n- **Footprint:** ~29 GB (FP8) · KV 32.0 KiB/token at fp8.\n- **On Dell Pro Max GB10:** present so the MoE-vs-dense comparison is like-for-like on precision — both at FP8, so any difference is architecture, not quantization. Served by qwen-hermes on :8503.',
}
MODEL_INFO['nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4'] = {
    "headline": 'NVIDIA Nemotron 3.5 Lightning 30B-A3B (NVFP4) — built for DGX Spark',
    "body": '- **Architecture:** hybrid Mamba-Transformer MoE, 52 layers of which only **6 are attention** (23 mamba + 23 MoE), 128 experts, top-6.\n- **Params:** 30B total / **3B active** · 1M context.\n- **Footprint:** ~21 GB (NVFP4) · KV **3.0 KiB/token** at fp8 — the cheapest KV in the catalog.\n- **On Dell Pro Max GB10:** NVIDIA positions this model explicitly for DGX Spark, for always-on agents doing high-volume work. The Mamba layers carry a constant-size SSM state rather than a context-growing cache, which is why 1M context is affordable here.',
}
MODEL_INFO['Qwen/Qwen3.6-35B-A3B-FP8'] = {
    "headline": "Alibaba Qwen3.6 35B-A3B (FP8) — the box's measured MoE reference",
    "body": '- **Architecture:** sparse MoE decoder, 40 layers, 256 experts, top-8, natively a VLM (vision tower present). Hybrid attention: **10 of 40 layers are full attention** (30 are linear attention).\n- **Params:** 35B total / **3B active** · 262K context.\n- **Footprint:** ~35 GB (FP8) · KV **10.0 KiB/token** at fp8 — matching the figure measured on this box.\n- **On Dell Pro Max GB10:** measured here at **61 tok/s** single-stream with MTP speculative decoding (53.8 without), 84% draft acceptance, and a 56.2 GiB peak under four concurrent requests. Needs `--moe-backend triton` + `VLLM_USE_DEEP_GEMM=0`; DeepGEMM asserts on sm_121. Served by gb10-markets on :8504.',
}
MODEL_INFO['nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4'] = {
    "headline": 'NVIDIA Nemotron 3 Super 120B-A12B (NVFP4) — big model, tiny KV',
    "body": '- **Architecture:** hybrid Mamba-Transformer MoE, 88 layers of which only **8 are attention** (40 mamba + 40 MoE), 512 routed experts, top-22.\n- **Params:** 120B total / **12B active** · 262K context.\n- **Footprint:** **80.4 GB measured on disk** — NOT the ~60 GB a flat 0.5 byte/param implies, because only the expert projections are NVFP4. KV **4.0 KiB/token** at fp8.\n- **On Dell Pro Max GB10:** a tight fit, not a comfortable one — 80.4 GB of weights on a 121 GB unified pool shared with the OS. NVIDIA publishes a DGX Spark deployment guide for it. Expect to cap `--max-model-len` hard. Remarkable property: a 120B model with less KV per token than a 3B dense one, because 80 of its 88 layers hold no growing cache.',
}
MODEL_INFO['poolside/Laguna-S-2.1-NVFP4'] = {
    "headline": 'Poolside Laguna S-2.1 (NVFP4) — frontier coding model on a desktop',
    "body": "- **Architecture:** sparse MoE decoder, 48 layers, 256 experts, top-10. Attention is **12 full + 36 sliding-window** of 48.\n- **Params:** 118B total / **8B active** · 1M context.\n- **Footprint:** **92.9 GiB measured on disk**, not the published ~71 GB — only the MoE expert projections are NVFP4 (~57% stays BF16). KV 24.0 KiB/token at fp8.\n- **On Dell Pro Max GB10:** the honest answer to 'will a frontier coding model fit on my desk'. It needs `--gpu-memory-utilization 0.92` to fit at all, ~14 min cold start, and 18 tok/s. Two API footguns: vLLM accepts `Authorization: Bearer` only, and `enable_thinking` must be set explicitly or the parser dumps the whole chain-of-thought into `content`.",
}

for _k, _v in {
    # Plain BF16 additions from the 2026-11-05 catalog rebuild. These MUST be
    # here: designed_precision() is what tells llm_inference a checkpoint is
    # BF16-native, and without an entry a requested FP16 becomes a raw float16
    # cast on BF16-trained activations -> inf/NaN -> a plausible-looking
    # throughput number from a broken model. FP16 is pre-checked in the UI, so
    # the gap was reachable with default settings.
    'Qwen/Qwen3-0.6B': ('BF16', 'released in BF16; small enough to run any precision well'),
    'Qwen/Qwen3-8B':   ('BF16', 'released in BF16; the BF16 half of the NVFP4-vs-BF16 pair'),
    'nvidia/Gemma-4-26B-A4B-NVFP4': ('NVFP4', 'pre-quantized NVFP4 checkpoint; loads only at FP4/NVFP4'),
    'Qwen/Qwen3.8-27B-FP8': ('FP8', 'released as FP8; block-FP8 weights'),
    'nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4': ('NVFP4', "pre-quantized NVFP4; NVIDIA's DGX Spark build"),
    'Qwen/Qwen3.6-35B-A3B-FP8': ('FP8', 'released as block-FP8 MoE; needs --moe-backend triton on sm_121'),
    'nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4': ('NVFP4', 'mixed NVFP4 — experts quantized, rest BF16'),
    'poolside/Laguna-S-2.1-NVFP4': ('NVFP4', 'mixed NVFP4 — only MoE expert projections quantized'),
}.items():
    DESIGNED_PRECISION[_k] = _v
