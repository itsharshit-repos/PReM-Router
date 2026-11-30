"""
Phase 2 Predictive Admission Controller and Request Router.

Lifecycle of a single request:
    1. Async residency check (Ollama /api/ps & /api/tags) — outside lock.
    2. Candidate profiling (exact tokenization & KV-cache bounds) — outside lock via worker thread.
    3. Atomic critical section (inside `ledger.lock`):
       - Live NVML snapshot + multi-objective utility scoring U(m, r).
       - Hardware ceiling check (reject impossible OOM requests immediately).
       - Immediate lease acquisition if a policy-ordered candidate fits right now.
    4. If saturated and `allow_queuing=True`, park in PredictiveRequestScheduler until promoted.
    5. Execute on Ollama (or dry-run) while holding the lease, and ALWAYS release + wake
       the next queued ticket in a `finally:` block.
"""

import asyncio
from datetime import datetime, timezone
import time
from typing import Dict, List, Optional, Tuple
import uuid
import httpx
from app.core.config import fingerprint_prompt, logger, settings
from app.profiling.gpu_monitor import gpu_monitor
from app.profiling.system_monitor import system_monitor
from app.routing.memory_ledger import VirtualVRAMLedger, virtual_vram_ledger
from app.routing.model_selector import (
    EvaluatedCandidateModel,
    PredictiveModelSelector,
    predictive_model_selector,
)
from app.routing.ollama_executor import OllamaExecutor, ollama_executor
from app.routing.scheduler import PredictiveRequestScheduler, predictive_scheduler
from app.schemas.routing import (
    AdmissionOutcome,
    InferenceExecutionSummary,
    RouteRequestPayload,
    RouteRequestResponse,
    RouterStateSnapshot,
    RoutingPolicy,
)

BYTES_PER_MIB = float(1024 * 1024)


class PredictiveAdmissionController:
    """Orchestrates memory-aware routing, virtual VRAM leasing, and priority queuing."""

    def __init__(
        self,
        ledger: VirtualVRAMLedger = virtual_vram_ledger,
        scheduler: PredictiveRequestScheduler = predictive_scheduler,
        selector: PredictiveModelSelector = predictive_model_selector,
        executor: OllamaExecutor = ollama_executor,
    ) -> None:
        self.ledger = ledger
        self.scheduler = scheduler
        self.selector = selector
        self.executor = executor

    async def _discover_ollama_residency(
        self,
    ) -> Tuple[Dict[str, Optional[float]], Dict[str, Optional[float]]]:
        """
        Lightweight async query against Ollama `/api/ps` (currently resident VRAM models)
        and `/api/tags` (disk sizes). Avoids redundant `/api/show` calls on unused models.
        """
        warm_map: Dict[str, Optional[float]] = {}
        disk_map: Dict[str, Optional[float]] = {}
        base = settings.ollama_base_url.rstrip("/")

        try:
            async with httpx.AsyncClient(timeout=settings.ollama_timeout_seconds) as client:
                ps_task = client.get(f"{base}/api/ps")
                tags_task = client.get(f"{base}/api/tags")
                ps_resp, tags_resp = await asyncio.gather(
                    ps_task, tags_task, return_exceptions=True
                )

                if isinstance(ps_resp, httpx.Response) and ps_resp.status_code == 200:
                    for item in ps_resp.json().get("models", []):
                        name = item.get("name") or item.get("model")
                        vram_b = item.get("size_vram")
                        if name:
                            warm_map[name] = round(vram_b / BYTES_PER_MIB, 2) if isinstance(vram_b, int) else None

                if isinstance(tags_resp, httpx.Response) and tags_resp.status_code == 200:
                    for item in tags_resp.json().get("models", []):
                        name = item.get("name") or item.get("model")
                        size_b = item.get("size")
                        if name and isinstance(size_b, int):
                            disk_map[name] = round(size_b / BYTES_PER_MIB, 2)
        except Exception as exc:
            logger.debug("Non-fatal error checking Ollama residency: %s", exc)

        return warm_map, disk_map

    @staticmethod
    def _order_candidates_by_policy(
        preferred_model: str,
        evaluated: List[EvaluatedCandidateModel],
        policy: RoutingPolicy,
    ) -> List[EvaluatedCandidateModel]:
        """Ranks valid candidates according to the caller's chosen RoutingPolicy."""
        valid = [c for c in evaluated if c.score_breakdown.profiling_valid]
        if policy == RoutingPolicy.STRICT:
            return [c for c in valid if c.model_name == preferred_model]

        if policy == RoutingPolicy.WARM_FIRST:
            return sorted(
                valid,
                key=lambda c: (
                    c.score_breakdown.currently_warm_in_vram,
                    c.score_breakdown.total_utility_score,
                ),
                reverse=True,
            )

        if policy == RoutingPolicy.UTILITY_OPTIMAL:
            return sorted(
                valid,
                key=lambda c: c.score_breakdown.total_utility_score,
                reverse=True,
            )

        # PREFERRED_WITH_FALLBACK: Try preferred first, then remaining models by utility score
        pref = [c for c in valid if c.model_name == preferred_model]
        others = sorted(
            [c for c in valid if c.model_name != preferred_model],
            key=lambda c: c.score_breakdown.total_utility_score,
            reverse=True,
        )
        return pref + others

    async def get_router_state(self) -> RouterStateSnapshot:
        """Returns a live snapshot of all active leases and waiting queue tickets."""
        gpu = gpu_monitor.get_telemetry()
        async with self.ledger.lock:
            q_summaries = self.scheduler.get_queued_summaries_unlocked()
            return self.ledger.build_snapshot_unlocked(gpu, q_summaries)

    async def route_and_execute(self, payload: RouteRequestPayload) -> RouteRequestResponse:
        """Main Phase 2 entrypoint executing predictive admission, queuing, and generation."""
        request_id = uuid.uuid4().hex[:12]
        t_start = time.perf_counter()
        timeout_s = payload.queue_timeout_seconds or settings.default_queue_timeout_seconds

        # Build deduplicated candidate list anchored by preferred_model
        cand_names: List[str] = [payload.preferred_model]
        if payload.routing_policy != RoutingPolicy.STRICT:
            for c_name in payload.candidate_models:
                if c_name not in cand_names:
                    cand_names.append(c_name)

        logger.info(
            "Routing request id=%s preferred='%s' candidates=%s policy=%s queue=%s prompt=%s",
            request_id,
            payload.preferred_model,
            cand_names,
            payload.routing_policy.value,
            payload.queue_policy.value,
            fingerprint_prompt(payload.prompt),
        )

        # Stage 1 (Unlocked): Gather residency, host RAM state, and candidate profiles without blocking the lock
        warm_map, disk_map = await self._discover_ollama_residency()
        sys_res = await asyncio.to_thread(system_monitor.get_system_resources)

        host_warnings: List[str] = []
        if sys_res.ram_usage_pct >= settings.host_ram_high_water_pct:
            host_warnings.append(
                f"Host RAM is critically high ({sys_res.ram_usage_pct:.1f}% >= {settings.host_ram_high_water_pct:.1f}%); "
                "cold loads risk OS paging or slow PCIe layer spill."
            )

        gpu_pre = gpu_monitor.get_telemetry()
        complexity, raw_profiles = await asyncio.to_thread(
            self.selector.profile_candidates_unlocked,
            candidate_names=cand_names,
            prompt=payload.prompt,
            max_new_tokens=payload.max_new_tokens,
            kv_dtype=payload.kv_dtype,
            batch_size=payload.batch_size,
            gpu_snapshot=gpu_pre,
        )

        # Stage 2 (Locked critical section): Atomic scoring, ceiling validation, and lease acquisition
        async with self.ledger.lock:
            gpu_live = gpu_monitor.get_telemetry()
            evaluated = self.selector.score_candidates_locked(
                raw_profiles=raw_profiles,
                complexity=complexity,
                max_new_tokens=payload.max_new_tokens,
                gpu=gpu_live,
                ledger=self.ledger,
                warm_models_map=warm_map,
                disk_size_map=disk_map,
            )

            all_breakdowns = [c.score_breakdown for c in evaluated]
            ordered_valid = self._order_candidates_by_policy(
                payload.preferred_model, evaluated, payload.routing_policy
            )

            if not ordered_valid:
                self.ledger.total_rejected += 1
                primary = evaluated[0]
                snap = self.ledger.build_snapshot_unlocked(
                    gpu_live, self.scheduler.get_queued_summaries_unlocked()
                )
                return RouteRequestResponse(
                    request_id=request_id,
                    outcome=AdmissionOutcome.REJECTED_PROFILING_UNAVAILABLE,
                    admitted=False,
                    requested_model=payload.preferred_model,
                    selected_model=None,
                    routing_policy=payload.routing_policy,
                    queue_policy=payload.queue_policy,
                    priority=payload.priority,
                    queued=False,
                    queue_wait_ms=0.0,
                    decision_reason=(
                        f"Cannot guarantee memory safety; exact profiling failed: "
                        f"{primary.score_breakdown.rejection_or_wait_reason}"
                    ),
                    prompt_analysis=complexity,
                    candidate_evaluations=all_breakdowns,
                    selected_kv_estimate=primary.kv_estimate,
                    gpu_telemetry_at_admission=gpu_live,
                    router_state_at_admission=snap,
                    execution=InferenceExecutionSummary(executed=False, dry_run=payload.dry_run),
                    warnings=host_warnings + primary.warnings,
                    timestamp_utc=datetime.now(timezone.utc),
                )

            # Reject immediately if NO candidate could ever fit inside the GPU's physical ceiling
            ceiling_fit = [c for c in ordered_valid if c.score_breakdown.fits_hardware_ceiling]
            if not ceiling_fit:
                self.ledger.total_rejected += 1
                best_try = ordered_valid[0]
                snap = self.ledger.build_snapshot_unlocked(
                    gpu_live, self.scheduler.get_queued_summaries_unlocked()
                )
                return RouteRequestResponse(
                    request_id=request_id,
                    outcome=AdmissionOutcome.REJECTED_HARDWARE_CEILING_EXCEEDED,
                    admitted=False,
                    requested_model=payload.preferred_model,
                    selected_model=None,
                    routing_policy=payload.routing_policy,
                    queue_policy=payload.queue_policy,
                    priority=payload.priority,
                    queued=False,
                    queue_wait_ms=0.0,
                    decision_reason=(
                        best_try.score_breakdown.rejection_or_wait_reason
                        or "All candidate models exceed the hardware usable VRAM ceiling."
                    ),
                    prompt_analysis=complexity,
                    candidate_evaluations=all_breakdowns,
                    selected_kv_estimate=best_try.kv_estimate,
                    gpu_telemetry_at_admission=gpu_live,
                    router_state_at_admission=snap,
                    execution=InferenceExecutionSummary(executed=False, dry_run=payload.dry_run),
                    warnings=host_warnings + best_try.warnings,
                    timestamp_utc=datetime.now(timezone.utc),
                )

            # Try immediate non-blocking admission across policy-ranked candidates
            immediate_winner: Optional[EvaluatedCandidateModel] = None
            immediate_reason: str = ""
            for cand in ceiling_fit:
                sb = cand.score_breakdown
                can_now, reason = self.ledger.can_admit_immediately_unlocked(
                    sb.incremental_cold_load_mib,
                    sb.adjusted_kv_cache_mib,
                    sb.stream_workspace_mib,
                    gpu_live,
                )
                if can_now:
                    immediate_winner = cand
                    immediate_reason = reason
                    break

            if immediate_winner is not None:
                sb = immediate_winner.score_breakdown
                is_fb = immediate_winner.model_name != payload.preferred_model
                self.ledger.acquire_lease_unlocked(
                    request_id=request_id,
                    model_name=immediate_winner.model_name,
                    prompt_tokens=int(immediate_winner.tokenizer.prompt_tokens or 0),
                    max_new_tokens=payload.max_new_tokens,
                    reserved_cold_weights_mib=sb.incremental_cold_load_mib,
                    reserved_kv_mib=sb.adjusted_kv_cache_mib,
                    reserved_workspace_mib=sb.stream_workspace_mib,
                    priority=payload.priority,
                    is_fallback=is_fb,
                )
                snap_at_adm = self.ledger.build_snapshot_unlocked(
                    gpu_live, self.scheduler.get_queued_summaries_unlocked()
                )
                admitted = True
                was_queued = False
                selected_cand = immediate_winner
                gpu_at_adm = gpu_live
                decision_reason = (
                    f"Selected '{selected_cand.model_name}' (utility={sb.total_utility_score:.3f}, "
                    f"tier={complexity.tier.value if complexity else 'standard'}). {immediate_reason}"
                )
            else:
                admitted = False
                was_queued = False
                selected_cand = ceiling_fit[0]
                gpu_at_adm = gpu_live
                snap_at_adm = self.ledger.build_snapshot_unlocked(
                    gpu_live, self.scheduler.get_queued_summaries_unlocked()
                )
                decision_reason = (
                    selected_cand.score_breakdown.rejection_or_wait_reason
                    or "GPU concurrency slots or effective VRAM temporarily saturated."
                )

        # Stage 3: Park in the predictive scheduler if saturated and queuing is allowed
        if not admitted:
            if not payload.allow_queuing:
                async with self.ledger.lock:
                    self.ledger.total_rejected += 1
                return RouteRequestResponse(
                    request_id=request_id,
                    outcome=AdmissionOutcome.REJECTED_INSUFFICIENT_VRAM_NO_QUEUE,
                    admitted=False,
                    requested_model=payload.preferred_model,
                    selected_model=None,
                    routing_policy=payload.routing_policy,
                    queue_policy=payload.queue_policy,
                    priority=payload.priority,
                    queued=False,
                    queue_wait_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                    decision_reason=f"Immediate admission unavailable and allow_queuing=False: {decision_reason}",
                    prompt_analysis=complexity,
                    candidate_evaluations=all_breakdowns,
                    selected_kv_estimate=selected_cand.kv_estimate,
                    gpu_telemetry_at_admission=gpu_at_adm,
                    router_state_at_admission=snap_at_adm,
                    execution=InferenceExecutionSummary(executed=False, dry_run=payload.dry_run),
                    warnings=host_warnings + selected_cand.warnings,
                    timestamp_utc=datetime.now(timezone.utc),
                )

            sb = selected_cand.score_breakdown
            is_fb = selected_cand.model_name != payload.preferred_model
            admitted, q_reason, gpu_at_adm, snap_at_adm = await self.scheduler.enqueue_and_wait(
                request_id=request_id,
                model_name=selected_cand.model_name,
                prompt_tokens=int(selected_cand.tokenizer.prompt_tokens or 0),
                max_new_tokens=payload.max_new_tokens,
                reserved_cold_weights_mib=sb.incremental_cold_load_mib,
                reserved_kv_mib=sb.adjusted_kv_cache_mib,
                reserved_workspace_mib=sb.stream_workspace_mib,
                priority=payload.priority,
                queue_policy=payload.queue_policy,
                is_fallback=is_fb,
                timeout_seconds=timeout_s,
                gpu_provider=gpu_monitor.get_telemetry,
            )
            was_queued = True
            decision_reason = q_reason

            if not admitted:
                outcome = (
                    AdmissionOutcome.REJECTED_QUEUE_FULL
                    if "Queue capacity reached" in decision_reason
                    else AdmissionOutcome.REJECTED_QUEUE_TIMEOUT
                )
                return RouteRequestResponse(
                    request_id=request_id,
                    outcome=outcome,
                    admitted=False,
                    requested_model=payload.preferred_model,
                    selected_model=None,
                    routing_policy=payload.routing_policy,
                    queue_policy=payload.queue_policy,
                    priority=payload.priority,
                    queued=True,
                    queue_wait_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                    decision_reason=decision_reason,
                    prompt_analysis=complexity,
                    candidate_evaluations=all_breakdowns,
                    selected_kv_estimate=selected_cand.kv_estimate,
                    gpu_telemetry_at_admission=gpu_at_adm,
                    router_state_at_admission=snap_at_adm,
                    execution=InferenceExecutionSummary(executed=False, dry_run=payload.dry_run),
                    warnings=host_warnings + selected_cand.warnings,
                    timestamp_utc=datetime.now(timezone.utc),
                )

        queue_wait_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        if was_queued:
            outcome = AdmissionOutcome.QUEUED_AND_ADMITTED
        elif selected_cand.model_name != payload.preferred_model:
            outcome = (
                AdmissionOutcome.UTILITY_ROUTED_IMMEDIATELY
                if payload.routing_policy == RoutingPolicy.UTILITY_OPTIMAL
                else AdmissionOutcome.FALLBACK_MODEL_ADMITTED
            )
        else:
            outcome = AdmissionOutcome.ADMITTED_IMMEDIATELY

        # Stage 4: Execute inference while holding the lease, and ALWAYS release + wake queue on exit
        try:
            exec_summary = await self.executor.execute_generate(
                model_name=selected_cand.model_name,
                prompt=payload.prompt,
                max_new_tokens=payload.max_new_tokens,
                dry_run=payload.dry_run,
                simulated_hold_seconds=payload.simulated_hold_seconds,
            )
        finally:
            await self.scheduler.release_and_schedule_next(
                request_id=request_id,
                gpu_provider=gpu_monitor.get_telemetry,
            )

        return RouteRequestResponse(
            request_id=request_id,
            outcome=outcome,
            admitted=True,
            requested_model=payload.preferred_model,
            selected_model=selected_cand.model_name,
            routing_policy=payload.routing_policy,
            queue_policy=payload.queue_policy,
            priority=payload.priority,
            queued=was_queued,
            queue_wait_ms=queue_wait_ms,
            decision_reason=decision_reason,
            prompt_analysis=complexity,
            candidate_evaluations=all_breakdowns,
            selected_kv_estimate=selected_cand.kv_estimate,
            gpu_telemetry_at_admission=gpu_at_adm,
            router_state_at_admission=snap_at_adm,
            execution=exec_summary,
            warnings=list(dict.fromkeys(host_warnings + selected_cand.warnings)),
            timestamp_utc=datetime.now(timezone.utc),
        )


admission_controller = PredictiveAdmissionController()