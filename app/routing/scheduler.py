"""
Deterministic Priority & Aging-SJF-KV Request Scheduler for PReM-Router Phase 2.

Why this exists:
    A naive `asyncio.Condition.notify_all()` wakes every waiting request in arbitrary order.
    Here, each queued request holds its own `asyncio.Future` ticket. Whenever an executing
    request finishes and releases its VRAM lease, the scheduler sorts waiting tickets by
    their dynamic `schedule_key` and wakes eligible requests in exact deterministic order.
"""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
import time
from typing import Callable, List, Tuple
from app.core.config import logger, settings
from app.routing.memory_ledger import VirtualVRAMLedger
from app.schemas.request import GPUTelemetry
from app.schemas.routing import QueuePolicy, QueuedTicketSummary, RouterStateSnapshot
from memory_ledger import virtual_vram_ledger


@dataclass
class QueueTicket:
    """A waiting request parked in the predictive scheduler until VRAM/slots open up."""
    request_id: str
    model_name: str
    prompt_tokens: int
    max_new_tokens: int
    reserved_cold_weights_mib: float
    reserved_kv_mib: float
    reserved_workspace_mib: float
    priority: int
    queue_policy: QueuePolicy
    is_fallback: bool
    arrival_monotonic: float
    enqueued_at_utc: datetime
    sequence_num: int
    future: asyncio.Future = field(repr=False)

    @property
    def total_required_mib(self) -> float:
        return round(
            self.reserved_cold_weights_mib + self.reserved_kv_mib + self.reserved_workspace_mib,
            4,
        )

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.max_new_tokens

    def compute_schedule_key(self, now_monotonic: float) -> float:
        """
        Lower key = scheduled FIRST.
        - FIFO: earliest arrival timestamp.
        - STRICT_PRIORITY: lowest priority number (1=urgent) with FIFO tie-break.
        - AGING_SJF_KV: small (VRAM * tokens) jobs drain quickly while wait-time aging
          smoothly lowers large jobs' keys so they never starve.
        """
        wait_sec = max(0.0, now_monotonic - self.arrival_monotonic)

        if self.queue_policy == QueuePolicy.FIFO:
            return self.arrival_monotonic

        if self.queue_policy == QueuePolicy.STRICT_PRIORITY:
            return float(self.priority) * 1000.0 + (self.sequence_num * 1e-4)

        # Default: AGING_SJF_KV
        work_score = (self.total_required_mib / 100.0) * (self.total_tokens / 512.0)
        priority_term = float(self.priority) * 0.35
        aging_credit = wait_sec * settings.scheduler_aging_rate_per_sec
        return round(work_score + priority_term - aging_credit, 5)


class PredictiveRequestScheduler:
    """Coordinates deterministic queue admission and lease release wakeups."""

    def __init__(self, ledger: VirtualVRAMLedger) -> None:
        self.ledger = ledger
        self._tickets: List[QueueTicket] = []
        self._seq_counter: int = 0

    def get_queued_summaries_unlocked(self) -> List[QueuedTicketSummary]:
        """Returns sorted inspection views of all waiting tickets. Caller must hold `ledger.lock`."""
        now_mono = time.perf_counter()
        ordered = sorted(
            self._tickets,
            key=lambda t: (t.compute_schedule_key(now_mono), t.sequence_num),
        )
        return [
            QueuedTicketSummary(
                request_id=t.request_id,
                target_model=t.model_name,
                priority=t.priority,
                required_incremental_vram_mib=t.total_required_mib,
                total_tokens=t.total_tokens,
                enqueued_at_utc=t.enqueued_at_utc,
                current_wait_ms=round((now_mono - t.arrival_monotonic) * 1000.0, 2),
                effective_schedule_key=t.compute_schedule_key(now_mono),
            )
            for t in ordered
        ]

    def _drain_eligible_tickets_unlocked(
        self, gpu_provider: Callable[[], GPUTelemetry]
    ) -> None:
        """
        Walks waiting tickets in deterministic schedule-key order and promotes every ticket
        that now fits in available concurrency slots and effective allocatable VRAM.
        """
        if not self._tickets:
            return

        now_mono = time.perf_counter()
        self._tickets.sort(
            key=lambda t: (t.compute_schedule_key(now_mono), t.sequence_num)
        )

        still_waiting: List[QueueTicket] = []
        for ticket in self._tickets:
            # Skip any ticket whose caller already timed out or disconnected
            if ticket.future.done():
                continue

            gpu = gpu_provider()
            # Re-check cold-load deduplication in case an active stream is already loading this model
            eff_cold_mib = (
                0.0
                if self.ledger.has_pending_cold_load_unlocked(ticket.model_name)
                else ticket.reserved_cold_weights_mib
            )

            can_admit, reason = self.ledger.can_admit_immediately_unlocked(
                eff_cold_mib,
                ticket.reserved_kv_mib,
                ticket.reserved_workspace_mib,
                gpu,
            )
            if can_admit:
                lease = self.ledger.acquire_lease_unlocked(
                    request_id=ticket.request_id,
                    model_name=ticket.model_name,
                    prompt_tokens=ticket.prompt_tokens,
                    max_new_tokens=ticket.max_new_tokens,
                    reserved_cold_weights_mib=eff_cold_mib,
                    reserved_kv_mib=ticket.reserved_kv_mib,
                    reserved_workspace_mib=ticket.reserved_workspace_mib,
                    priority=ticket.priority,
                    is_fallback=ticket.is_fallback,
                )
                # Build snapshot reflecting remaining tickets after this promotion
                snap = self.ledger.build_snapshot_unlocked(gpu)
                if not ticket.future.done():
                    ticket.future.set_result((lease, reason, gpu, snap))
            else:
                still_waiting.append(ticket)

        self._tickets = still_waiting

    async def enqueue_and_wait(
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
        queue_policy: QueuePolicy,
        is_fallback: bool,
        timeout_seconds: float,
        gpu_provider: Callable[[], GPUTelemetry],
    ) -> Tuple[bool, str, GPUTelemetry, RouterStateSnapshot]:
        """Parks a request ticket in the queue and awaits wakeup or timeout."""
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()

        async with self.ledger.lock:
            if len(self._tickets) >= self.ledger.max_queue_size:
                self.ledger.total_rejected += 1
                gpu = gpu_provider()
                snap = self.ledger.build_snapshot_unlocked(
                    gpu, self.get_queued_summaries_unlocked()
                )
                return (
                    False,
                    f"Queue capacity reached ({len(self._tickets)}/{self.ledger.max_queue_size} waiting).",
                    gpu,
                    snap,
                )

            self._seq_counter += 1
            ticket = QueueTicket(
                request_id=request_id,
                model_name=model_name,
                prompt_tokens=prompt_tokens,
                max_new_tokens=max_new_tokens,
                reserved_cold_weights_mib=reserved_cold_weights_mib,
                reserved_kv_mib=reserved_kv_mib,
                reserved_workspace_mib=reserved_workspace_mib,
                priority=priority,
                queue_policy=queue_policy,
                is_fallback=is_fallback,
                arrival_monotonic=time.perf_counter(),
                enqueued_at_utc=datetime.now(timezone.utc),
                sequence_num=self._seq_counter,
                future=fut,
            )
            self._tickets.append(ticket)
            self.ledger.total_queued += 1
            logger.info(
                "Queued ticket: id=%s model='%s' policy=%s req=%.2f MiB depth=%d/%d",
                request_id,
                model_name,
                queue_policy.value,
                ticket.total_required_mib,
                len(self._tickets),
                self.ledger.max_queue_size,
            )

        try:
            _lease, reason, gpu_adm, snap_adm = await asyncio.wait_for(
                fut, timeout=timeout_seconds
            )
            return True, f"Admitted from {queue_policy.value} queue: {reason}", gpu_adm, snap_adm
        except asyncio.TimeoutError:
            async with self.ledger.lock:
                self._tickets = [t for t in self._tickets if t.request_id != request_id]
                if not fut.done():
                    fut.cancel()
                self.ledger.total_rejected += 1
                gpu_now = gpu_provider()
                snap_now = self.ledger.build_snapshot_unlocked(
                    gpu_now, self.get_queued_summaries_unlocked()
                )
                return (
                    False,
                    f"Queue wait timeout ({timeout_seconds:.1f}s) expired waiting for VRAM/concurrency.",
                    gpu_now,
                    snap_now,
                )

    async def release_and_schedule_next(
        self,
        request_id: str,
        gpu_provider: Callable[[], GPUTelemetry],
    ) -> None:
        """Releases an active VRAM lease and immediately promotes eligible queued requests."""
        async with self.ledger.lock:
            self.ledger.release_lease_unlocked(request_id)
            self._drain_eligible_tickets_unlocked(gpu_provider)


predictive_scheduler = PredictiveRequestScheduler(ledger=virtual_vram_ledger)