"""
Two-Tier Virtual VRAM Ledger for PReM-Router Phase 2.

Why this exists:
    NVML only reports memory that has ALREADY been allocated on the GPU. When multiple
    requests arrive concurrently, they have not yet generated their future tokens—so NVML
    makes the GPU look freer than it will be 5 seconds later (a TOCTOU race condition).

    This ledger acts as an atomic accounting book. Before any request touches Ollama, it
    locks a "lease" covering its cold weights (deduplicated), block-scale adjusted KV cache,
    and per-stream workspace buffer. Effective allocatable VRAM is always:
        NVML_Free - Safety_Margin - Sum(In_Flight_Leases).
"""

import asyncio
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
from app.core.config import logger, settings
from app.schemas.request import GPUTelemetry, KVDtype
from app.schemas.routing import InFlightLease, QueuedTicketSummary, RouterStateSnapshot


# Quantized KV caches in llama.cpp/ggml store a 2-byte FP16 scale per 32-element block:
# - q8_0: (32 * 1B + 2B scale) / 32B = 34/32 = 1.0625x nominal
# - q4_0: (16B nibbles + 2B scale) / 16B = 18/16 = 1.125x nominal
KV_BLOCK_SCALE_OVERHEAD: Dict[KVDtype, float] = {
    KVDtype.FP32: 1.0,
    KVDtype.FP16: 1.0,
    KVDtype.BF16: 1.0,
    KVDtype.FP8_E4M3: 1.0,
    KVDtype.FP8_E5M2: 1.0,
    KVDtype.INT8: 1.0,
    KVDtype.Q8_0: 34.0 / 32.0,
    KVDtype.Q4_0: 18.0 / 16.0,
}


class VirtualVRAMLedger:
    """Coroutine-safe ledger tracking active GPU memory leases and historical admission counts."""

    def __init__(
        self,
        max_concurrent: int = settings.max_concurrent_requests,
        max_queue_size: int = settings.max_queue_size,
        safety_margin_mib: float = settings.vram_safety_margin_mib,
        workspace_overhead_mib: float = settings.stream_workspace_overhead_mib,
    ) -> None:
        self.max_concurrent = max_concurrent
        self.max_queue_size = max_queue_size
        self.safety_margin_mib = safety_margin_mib
        self.workspace_overhead_mib = workspace_overhead_mib

        # Single mutex guarding all ledger state mutations and scheduler queue checks
        self._lock = asyncio.Lock()
        self._leases: Dict[str, InFlightLease] = {}

        # Audit counters for research telemetry
        self.total_admitted: int = 0
        self.total_queued: int = 0
        self.total_fallback_routed: int = 0
        self.total_rejected: int = 0

    @property
    def lock(self) -> asyncio.Lock:
        return self._lock

    def has_pending_cold_load_unlocked(self, model_name: str) -> bool:
        """
        Checks if another active request is ALREADY reserving cold-load weights for this model.
        Prevents double-charging ~2150 MiB if two qwen2.5:3b requests arrive simultaneously.
        """
        norm = model_name.strip().lower()
        return any(
            lease.model_name.strip().lower() == norm and lease.reserved_cold_weights_mib > 0.0
            for lease in self._leases.values()
        )

    def compute_budget_unlocked(
        self, gpu: GPUTelemetry
    ) -> Tuple[float, float, float, float, Optional[float]]:
        """
        Calculates current reserved totals and remaining effective allocatable VRAM (MiB).
        Caller must hold `self._lock`.
        """
        res_weights = round(sum(l.reserved_cold_weights_mib for l in self._leases.values()), 4)
        res_kv = round(sum(l.reserved_kv_mib for l in self._leases.values()), 4)
        res_ws = round(sum(l.reserved_workspace_mib for l in self._leases.values()), 4)
        total_res = round(res_weights + res_kv + res_ws, 4)

        if not gpu.available or gpu.free_vram_mib is None:
            return res_weights, res_kv, res_ws, total_res, None

        effective_allocatable = round(
            gpu.free_vram_mib - self.safety_margin_mib - total_res, 2
        )
        return res_weights, res_kv, res_ws, total_res, effective_allocatable

    def check_hardware_ceiling(
        self,
        incremental_cold_weights_mib: float,
        adjusted_kv_mib: float,
        workspace_mib: float,
        gpu: GPUTelemetry,
    ) -> Tuple[bool, str]:
        """
        Sanity check: could this single request EVER fit on the GPU even if zero other
        requests were running? If not, reject immediately instead of letting it sit in a queue forever.
        """
        total_req = incremental_cold_weights_mib + adjusted_kv_mib + workspace_mib
        if not gpu.available or gpu.total_vram_mib is None:
            return True, "GPU telemetry unavailable; hardware ceiling check bypassed."

        usable_ceiling = gpu.total_vram_mib - self.safety_margin_mib
        if total_req > usable_ceiling:
            return (
                False,
                f"Required VRAM ({total_req:.2f} MiB = {incremental_cold_weights_mib:.1f} MiB weights + "
                f"{adjusted_kv_mib:.2f} MiB KV + {workspace_mib:.1f} MiB workspace) exceeds the GPU's "
                f"usable ceiling ({usable_ceiling:.2f} MiB = {gpu.total_vram_mib:.1f} MiB total - "
                f"{self.safety_margin_mib:.1f} MiB safety margin).",
            )
        return True, "Fits within hardware usable VRAM ceiling."

    def can_admit_immediately_unlocked(
        self,
        incremental_cold_weights_mib: float,
        adjusted_kv_mib: float,
        workspace_mib: float,
        gpu: GPUTelemetry,
    ) -> Tuple[bool, str]:
        """
        Determines whether both concurrency slots and current effective VRAM permit instant execution.
        Caller must hold `self._lock`.
        """
        active_cnt = len(self._leases)
        if active_cnt >= self.max_concurrent:
            return (
                False,
                f"Concurrency limit reached ({active_cnt}/{self.max_concurrent} active streams).",
            )

        _, _, _, total_res, eff_alloc = self.compute_budget_unlocked(gpu)
        total_req = round(incremental_cold_weights_mib + adjusted_kv_mib + workspace_mib, 4)

        if eff_alloc is not None and total_req > eff_alloc:
            return (
                False,
                f"Insufficient effective VRAM: need {total_req:.2f} MiB "
                f"(weights={incremental_cold_weights_mib:.1f}, kv={adjusted_kv_mib:.2f}, ws={workspace_mib:.1f}), "
                f"but only {eff_alloc:.2f} MiB is allocatable "
                f"(NVML free={gpu.free_vram_mib:.2f} MiB, in-flight reserved={total_res:.2f} MiB, "
                f"safety margin={self.safety_margin_mib:.0f} MiB).",
            )

        return (
            True,
            f"Admitted: {total_req:.2f} MiB <= {eff_alloc if eff_alloc is not None else 'N/A'} MiB "
            f"allocatable VRAM (slot {active_cnt + 1}/{self.max_concurrent}).",
        )

    def acquire_lease_unlocked(
        self,
        *,
        request_id: str,
        model_name: str,
        prompt_tokens: int,
        max_new_tokens: int,
        reserved_cold_weights_mib: float,
        reserved_kv_mib: float,
        reserved_workspace_mib: float,
        priority: int,
        is_fallback: bool = False,
    ) -> InFlightLease:
        """Records a new virtual VRAM reservation. Caller must hold `self._lock`."""
        total_mib = round(
            reserved_cold_weights_mib + reserved_kv_mib + reserved_workspace_mib, 4
        )
        lease = InFlightLease(
            request_id=request_id,
            model_name=model_name,
            prompt_tokens=prompt_tokens,
            max_new_tokens=max_new_tokens,
            reserved_cold_weights_mib=round(reserved_cold_weights_mib, 4),
            reserved_kv_mib=round(reserved_kv_mib, 4),
            reserved_workspace_mib=round(reserved_workspace_mib, 4),
            total_reserved_mib=total_mib,
            priority=priority,
            acquired_at_utc=datetime.now(timezone.utc),
        )
        self._leases[request_id] = lease
        self.total_admitted += 1
        if is_fallback:
            self.total_fallback_routed += 1

        logger.info(
            "Lease acquired: id=%s model='%s' total=%.2f MiB (weights=%.1f, kv=%.2f, ws=%.1f) active=%d/%d",
            request_id,
            model_name,
            total_mib,
            reserved_cold_weights_mib,
            reserved_kv_mib,
            reserved_workspace_mib,
            len(self._leases),
            self.max_concurrent,
        )
        return lease

    def release_lease_unlocked(self, request_id: str) -> Optional[InFlightLease]:
        """Frees an active reservation upon completion or error. Caller must hold `self._lock`."""
        removed = self._leases.pop(request_id, None)
        if removed is not None:
            logger.info(
                "Lease released: id=%s model='%s' freed=%.2f MiB active=%d/%d",
                request_id,
                removed.model_name,
                removed.total_reserved_mib,
                len(self._leases),
                self.max_concurrent,
            )
        return removed

    def build_snapshot_unlocked(
        self,
        gpu: GPUTelemetry,
        queued_summaries: Optional[List[QueuedTicketSummary]] = None,
    ) -> RouterStateSnapshot:
        """Constructs an immutable telemetry snapshot of ledger + queue state."""
        res_w, res_kv, res_ws, tot_res, eff_alloc = self.compute_budget_unlocked(gpu)
        q_list = queued_summaries or []
        return RouterStateSnapshot(
            active_requests_count=len(self._leases),
            max_concurrent_requests=self.max_concurrent,
            queued_requests_count=len(q_list),
            max_queue_size=self.max_queue_size,
            nvml_total_vram_mib=gpu.total_vram_mib if gpu.available else None,
            nvml_used_vram_mib=gpu.used_vram_mib if gpu.available else None,
            nvml_free_vram_mib=gpu.free_vram_mib if gpu.available else None,
            vram_safety_margin_mib=self.safety_margin_mib,
            reserved_cold_weights_mib=res_w,
            reserved_kv_cache_mib=res_kv,
            reserved_workspace_mib=res_ws,
            total_in_flight_reserved_mib=tot_res,
            effective_allocatable_vram_mib=eff_alloc,
            active_leases=list(self._leases.values()),
            queued_tickets=q_list,
            total_admitted_historical=self.total_admitted,
            total_queued_historical=self.total_queued,
            total_fallback_routed_historical=self.total_fallback_routed,
            total_rejected_historical=self.total_rejected,
            timestamp_utc=datetime.now(timezone.utc),
        )


virtual_vram_ledger = VirtualVRAMLedger()