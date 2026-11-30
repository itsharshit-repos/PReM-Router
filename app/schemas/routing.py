"""
Pydantic v2 data contracts for Phase 2 Predictive Resource and Memory-Aware Routing.
"""

from datetime import datetime
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field
from app.schemas.request import GPUTelemetry, KVCacheEstimateResult, KVDtype


class RoutingPolicy(str, Enum):
    """Strategy used by the router to choose between candidate models."""
    UTILITY_OPTIMAL = "utility_optimal"  # Picks highest multi-objective utility score U(m, r)
    PREFERRED_WITH_FALLBACK = "preferred_with_fallback"  # Uses preferred if it fits now; otherwise falls back
    WARM_FIRST = "warm_first"  # Strongly favors models already resident in GPU VRAM
    STRICT = "strict"  # Never downgrades/switches; queues or rejects on preferred_model


class QueuePolicy(str, Enum):
    """Scheduling discipline used when GPU slots or VRAM are temporarily saturated."""
    AGING_SJF_KV = "aging_sjf_kv"  # Smallest (VRAM * tokens) jobs first, with anti-starvation aging
    FIFO = "fifo"  # Strict first-in, first-out arrival order
    STRICT_PRIORITY = "strict_priority"  # Priority 1..10 first, FIFO tie-breaker


class PromptComplexityTier(str, Enum):
    """Deterministic complexity bucket inferred from prompt length, horizon, and structure."""
    LIGHTWEIGHT = "lightweight"
    STANDARD = "standard"
    COMPLEX = "complex"


class AdmissionOutcome(str, Enum):
    """Explicit routing/admission decision recorded for auditability and benchmarking."""
    ADMITTED_IMMEDIATELY = "admitted_immediately"
    UTILITY_ROUTED_IMMEDIATELY = "utility_routed_immediately"
    FALLBACK_MODEL_ADMITTED = "fallback_model_admitted"
    QUEUED_AND_ADMITTED = "queued_and_admitted"
    REJECTED_HARDWARE_CEILING_EXCEEDED = "rejected_hardware_ceiling_exceeded"
    REJECTED_INSUFFICIENT_VRAM_NO_QUEUE = "rejected_insufficient_vram_no_queue"
    REJECTED_QUEUE_FULL = "rejected_queue_full"
    REJECTED_QUEUE_TIMEOUT = "rejected_queue_timeout"
    REJECTED_PROFILING_UNAVAILABLE = "rejected_profiling_unavailable"


class PromptComplexityAnalysis(BaseModel):
    """Explainable summary of why a prompt was classified as lightweight, standard, or complex."""
    tier: PromptComplexityTier
    complexity_score: float = Field(..., ge=0.0, le=1.0)
    prompt_tokens: int
    max_new_tokens: int
    structural_markers_found: List[str] = Field(default_factory=list)


class CandidateScoreBreakdown(BaseModel):
    """Full memory decomposition and multi-objective utility breakdown for one candidate model."""
    model_name: str
    profiling_valid: bool
    currently_warm_in_vram: bool
    pending_cold_load_in_flight: bool
    static_weights_vram_mib: float
    incremental_cold_load_mib: float
    exact_kv_cache_mib: float
    block_scale_overhead_factor: float
    adjusted_kv_cache_mib: float
    stream_workspace_mib: float
    total_incremental_vram_mib: float
    fits_hardware_ceiling: bool
    fits_immediate_allocatable_vram: bool
    quality_affinity_score: float
    warmth_bonus_score: float
    vram_pressure_penalty: float
    kv_rate_penalty: float
    total_utility_score: float
    rejection_or_wait_reason: Optional[str] = None


class InFlightLease(BaseModel):
    """An active virtual VRAM reservation locked in the ledger while a request executes."""
    request_id: str
    model_name: str
    prompt_tokens: int
    max_new_tokens: int
    reserved_cold_weights_mib: float
    reserved_kv_mib: float
    reserved_workspace_mib: float
    total_reserved_mib: float
    priority: int
    acquired_at_utc: datetime


class QueuedTicketSummary(BaseModel):
    """Read-only view of a request currently waiting inside the predictive scheduler."""
    request_id: str
    target_model: str
    priority: int
    required_incremental_vram_mib: float
    total_tokens: int
    enqueued_at_utc: datetime
    current_wait_ms: float
    effective_schedule_key: float


class RouterStateSnapshot(BaseModel):
    """Live snapshot returned by GET /router/state and embedded in routing responses."""
    active_requests_count: int
    max_concurrent_requests: int
    queued_requests_count: int
    max_queue_size: int
    nvml_total_vram_mib: Optional[float] = None
    nvml_used_vram_mib: Optional[float] = None
    nvml_free_vram_mib: Optional[float] = None
    vram_safety_margin_mib: float
    reserved_cold_weights_mib: float
    reserved_kv_cache_mib: float
    reserved_workspace_mib: float
    total_in_flight_reserved_mib: float
    effective_allocatable_vram_mib: Optional[float] = None
    active_leases: List[InFlightLease] = Field(default_factory=list)
    queued_tickets: List[QueuedTicketSummary] = Field(default_factory=list)
    total_admitted_historical: int
    total_queued_historical: int
    total_fallback_routed_historical: int
    total_rejected_historical: int
    timestamp_utc: datetime


class RouteRequestPayload(BaseModel):
    """Input JSON contract for POST /route/request."""
    preferred_model: str = Field(
        default="qwen2.5:3b",
        min_length=1,
        examples=["qwen2.5:3b", "llama3.2:1b"],
    )
    candidate_models: List[str] = Field(
        default_factory=lambda: ["qwen2.5:3b", "llama3.2:1b"],
        description="Pool of local models the router is allowed to evaluate",
    )
    routing_policy: RoutingPolicy = Field(default=RoutingPolicy.UTILITY_OPTIMAL)
    queue_policy: QueuePolicy = Field(default=QueuePolicy.AGING_SJF_KV)
    priority: int = Field(
        default=5,
        ge=1,
        le=10,
        description="1 = highest priority, 10 = lowest priority",
    )
    prompt: str = Field(..., min_length=1)
    max_new_tokens: int = Field(default=256, gt=0, le=32768)
    kv_dtype: Optional[KVDtype] = Field(default=KVDtype.FP16)
    batch_size: int = Field(default=1, gt=0, le=64)
    allow_queuing: bool = Field(default=True)
    queue_timeout_seconds: Optional[float] = Field(default=None, gt=0.0, le=300.0)
    dry_run: bool = Field(
        default=False,
        description="If True, executes full routing/ledger/queue lifecycle without calling Ollama /api/generate",
    )
    simulated_hold_seconds: float = Field(
        default=0.0,
        ge=0.0,
        le=30.0,
        description="Optional sleep duration in dry_run mode to simulate active GPU execution time",
    )


class InferenceExecutionSummary(BaseModel):
    """Execution result and throughput metrics returned by Ollama (or dry-run simulator)."""
    executed: bool
    dry_run: bool
    response_text: Optional[str] = None
    actual_prompt_eval_count: Optional[int] = None
    actual_eval_count: Optional[int] = None
    total_duration_ms: Optional[float] = None
    load_duration_ms: Optional[float] = None
    eval_duration_ms: Optional[float] = None
    tokens_per_second: Optional[float] = None
    error: Optional[str] = None


class RouteRequestResponse(BaseModel):
    """Complete Phase 2 routing decision, memory audit, and execution payload."""
    request_id: str
    outcome: AdmissionOutcome
    admitted: bool
    requested_model: str
    selected_model: Optional[str] = None
    routing_policy: RoutingPolicy
    queue_policy: QueuePolicy
    priority: int
    queued: bool
    queue_wait_ms: float
    decision_reason: str
    prompt_analysis: Optional[PromptComplexityAnalysis] = None
    candidate_evaluations: List[CandidateScoreBreakdown] = Field(default_factory=list)
    selected_kv_estimate: Optional[KVCacheEstimateResult] = None
    gpu_telemetry_at_admission: GPUTelemetry
    router_state_at_admission: RouterStateSnapshot
    execution: InferenceExecutionSummary
    warnings: List[str] = Field(default_factory=list)
    timestamp_utc: datetime