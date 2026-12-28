"""menro: the MP-03 model family architecture (flat decoder built for tokens/s), by Manprot."""
import os

# Flash / mem-efficient SDPA kernels on RDNA3 (RX 7600) are gated behind this flag in PyTorch's ROCm build.
# They are ~10x faster than the math fallback, so enable them before torch is imported. No effect on NVIDIA.
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
