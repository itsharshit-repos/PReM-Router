"""
Configuration and structured logging setup for PReM-Router (Phase 1 & Phase 2).
Binds strictly to 127.0.0.1 by default and redacts prompt text in logs for privacy.
"""

import hashlib
import logging
import sys
from typing import Dict, List, Optional
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class StaticArchSpec(BaseModel):
    """
    Verified architectural specs and conservative static VRAM weight estimates.
    Used when Ollama /api/show is unavailable or to estimate cold-load weight memory.
    """
    architecture_family: str
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    hidden_size: int
    explicit_head_dim: Optional[int] = None
    estimated_weights_vram_mib: float = Field(
        default=1500.0,
        description="Conservative static weight + ggml compute graph VRAM footprint (MiB)",
    )
    base_quality_prior: float = Field(
        default=0.75,
        ge=0.0,
        le=1.0,
        description="Normalized capability prior in [0, 1] used by the multi-objective utility router",
    )
    uses_sliding_window: bool = False
    is_hybrid_or_nonstandard: bool = False


# Empirical hardware priors calibrated for Llama 3.2 1B (Q8_0) and Qwen 2.5 3B (Q4_K_M)
KNOWN_MODEL_ARCHITECTURES: Dict[str, StaticArchSpec] = {
    "llama3.2:1b": StaticArchSpec(
        architecture_family="llama",
        num_hidden_layers=16,
        num_attention_heads=32,
        num_key_value_heads=8,
        hidden_size=2048,
        explicit_head_dim=64,
        estimated_weights_vram_mib=1320.0,
        base_quality_prior=0.68,
        uses_sliding_window=False,
        is_hybrid_or_nonstandard=False,
    ),
    "qwen2.5:3b": StaticArchSpec(
        architecture_family="qwen2",
        num_hidden_layers=36,
        num_attention_heads=16,
        num_key_value_heads=2,
        hidden_size=2048,
        explicit_head_dim=128,
        estimated_weights_vram_mib=2150.0,
        base_quality_prior=0.94,
        uses_sliding_window=False,
        is_hybrid_or_nonstandard=False,
    ),
}

# Primary exact Hugging Face tokenizer mapping (uses your PREM_HF_TOKEN for Meta repos)
DEFAULT_TOKENIZER_MAP: Dict[str, str] = {
    "llama3.2:1b": "meta-llama/Llama-3.2-1B",
    "llama3.2:1b-instruct-q4_K_M": "meta-llama/Llama-3.2-1B-Instruct",
    "qwen2.5:3b": "Qwen/Qwen2.5-3B",
    "qwen2.5:3b-instruct": "Qwen/Qwen2.5-3B-Instruct",
}

# Backup un-gated exact mirrors if a terminal session does not have PREM_HF_TOKEN exported
UNGATED_TOKENIZER_FALLBACKS: Dict[str, List[str]] = {
    "llama3.2": [
        "unsloth/Llama-3.2-1B-Instruct",
        "NousResearch/Llama-3.2-1B",
    ],
    "qwen2.5": [
        "Qwen/Qwen2.5-3B",
        "Qwen/Qwen2.5-1.5B",
    ],
}


class Settings(BaseSettings):
    """Application settings loaded from environment variables with the PREM_ prefix."""

    app_name: str = "PReM-Router Phase 2 Predictive Router"
    app_version: str = "0.2.0"
    bind_host: str = Field(default="127.0.0.1", description="Localhost-only bind address")
    bind_port: int = Field(default=8000, ge=1024, le=65535)

    # Local Ollama server connection timeouts
    ollama_base_url: str = Field(default="http://127.0.0.1:11434")
    ollama_timeout_seconds: float = Field(default=5.0, gt=0.0)
    ollama_inference_timeout_seconds: float = Field(
        default=120.0,
        gt=0.0,
        description="Generous timeout for active token generation calls",
    )

    # Hardware safety margins for the 6144 MiB RTX 3050 Laptop GPU
    gpu_device_index: int = Field(default=0, ge=0)
    vram_safety_margin_mib: float = Field(
        default=512.0,
        ge=0.0,
        description="Untouchable VRAM buffer reserved to protect Windows DWM and CUDA context",
    )
    stream_workspace_overhead_mib: float = Field(
        default=96.0,
        ge=0.0,
        description="Per-stream activation scratchpad and attention compute buffer reserve (MiB)",
    )
    cold_model_graph_multiplier: float = Field(
        default=1.12,
        ge=1.0,
        le=1.5,
        description="Accounts for ~12% ggml compute-graph overhead above raw disk file size",
    )
    host_ram_high_water_pct: float = Field(
        default=92.0,
        ge=50.0,
        le=99.0,
        description="Warns if host RAM is too full to safely tolerate PCIe layer offloading",
    )

    # Phase 2 Concurrency & Priority Scheduler Controls
    max_concurrent_requests: int = Field(
        default=2,
        ge=1,
        le=32,
        description="Max simultaneous active streams allowed on the single laptop GPU",
    )
    max_queue_size: int = Field(
        default=24,
        ge=0,
        le=256,
        description="Max waiting tickets before rejecting new bursts with QUEUE_FULL",
    )
    default_queue_timeout_seconds: float = Field(
        default=30.0,
        gt=0.0,
        le=300.0,
        description="How long a queued request waits for VRAM before timing out cleanly",
    )
    scheduler_aging_rate_per_sec: float = Field(
        default=0.25,
        ge=0.0,
        description="Priority boost per second waited in AGING_SJF_KV mode to prevent starvation",
    )

    # Multi-Objective Utility Function Weights:
    # U(m, r) = w_q * Quality + w_w * Warmth - w_p * VRAMPressure - w_k * KVRate
    utility_weight_quality: float = Field(default=0.50, ge=0.0)
    utility_weight_warmth: float = Field(default=0.25, ge=0.0)
    utility_weight_vram_pressure: float = Field(default=0.20, ge=0.0)
    utility_weight_kv_rate: float = Field(default=0.05, ge=0.0)

    # Tokenizer & Metadata settings
    hf_token: Optional[str] = Field(
        default=None,
        description="Read from PREM_HF_TOKEN env var; never hardcode secrets in source code",
    )
    tokenizer_local_files_only: bool = Field(default=False)
    tokenizer_map: Dict[str, str] = Field(default_factory=lambda: dict(DEFAULT_TOKENIZER_MAP))
    enable_static_arch_fallback: bool = Field(default=True)

    log_level: str = Field(default="INFO")
    log_redact_prompts: bool = Field(
        default=True,
        description="When True, logs only a SHA-256 prefix and char length instead of raw prompts",
    )

    model_config = SettingsConfigDict(
        env_prefix="PREM_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()


def setup_logging() -> logging.Logger:
    """Sets up clean timestamped structured logs to stdout."""
    logger = logging.getLogger("prem_router")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S%z",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))
    logger.propagate = False
    return logger


logger = setup_logging()


def fingerprint_prompt(prompt: str) -> str:
    """Produces a privacy-safe hash summary of a prompt for structured logs."""
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]
    if settings.log_redact_prompts:
        return f"<redacted:sha256={digest},chars={len(prompt)}>"
    preview = prompt[:32].replace("\n", "\\n")
    return f"<raw_preview='{preview}...',sha256={digest},chars={len(prompt)}>"