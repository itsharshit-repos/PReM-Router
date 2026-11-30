"""
Phase 2 Concurrent Routing & Queue Scheduling Benchmark Harness.

Fires a 5-request burst staggered over 100ms against the live Virtual VRAM Ledger
and RTX 3050 NVML telemetry to empirically record:
  1. Lightweight prompt routing under UTILITY_OPTIMAL
  2. Complex code/math prompt routing under UTILITY_OPTIMAL
  3. Large generation job entering the queue when max_concurrent_requests=2 is full
  4. Small, high-priority job entering later and bypassing #3 via AGING_SJF_KV
  5. Extreme batch/FP32 context request rejected immediately by the 5632 MiB hardware ceiling
"""

import asyncio
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.profiling.gpu_monitor import gpu_monitor
from app.routing.admission_controller import admission_controller
from app.schemas.request import KVDtype
from app.schemas.routing import QueuePolicy, RouteRequestPayload, RoutingPolicy


WORKLOAD_BURST: List[Dict[str, Any]] = [
    {
        "scenario": "1_lightweight_utility_auto",
        "delay_s": 0.0,
        "payload": RouteRequestPayload(
            preferred_model="qwen2.5:3b",
            candidate_models=["qwen2.5:3b", "llama3.2:1b"],
            routing_policy=RoutingPolicy.UTILITY_OPTIMAL,
            queue_policy=QueuePolicy.AGING_SJF_KV,
            priority=5,
            prompt="What is the capital of France? Answer in one word.",
            max_new_tokens=32,
            kv_dtype=KVDtype.FP16,
            dry_run=True,
            simulated_hold_seconds=0.35,
        ),
    },
    {
        "scenario": "2_complex_architecture_analysis",
        "delay_s": 0.02,
        "payload": RouteRequestPayload(
            preferred_model="qwen2.5:3b",
            candidate_models=["qwen2.5:3b", "llama3.2:1b"],
            routing_policy=RoutingPolicy.UTILITY_OPTIMAL,
            queue_policy=QueuePolicy.AGING_SJF_KV,
            priority=3,
            prompt=(
                "Compare and contrast Grouped-Query Attention (GQA) and Multi-Head Latent Attention (MLA). "
                "Derive the asymptotic KV-cache memory complexity O(n) equation step-by-step and provide "
                "a Python class implementation demonstrating tensor shape projections."
            ),
            max_new_tokens=1024,
            kv_dtype=KVDtype.FP16,
            dry_run=True,
            simulated_hold_seconds=0.40,
        ),
    },
    {
        "scenario": "3_queued_large_generation",
        "delay_s": 0.06,
        "payload": RouteRequestPayload(
            preferred_model="qwen2.5:3b",
            candidate_models=["qwen2.5:3b", "llama3.2:1b"],
            routing_policy=RoutingPolicy.PREFERRED_WITH_FALLBACK,
            queue_policy=QueuePolicy.AGING_SJF_KV,
            priority=6,
            prompt=(
                "Write a comprehensive architectural benchmark analysis of PCIe Gen4 memory bandwidth "
                "constraints on 6GB laptop GPUs when serving quantized GGUF models."
            ) * 3,
            max_new_tokens=2048,
            kv_dtype=KVDtype.FP16,
            dry_run=True,
            simulated_hold_seconds=0.20,
        ),
    },
    {
        "scenario": "4_queued_short_fast_sjf_bypass",
        "delay_s": 0.09,
        "payload": RouteRequestPayload(
            preferred_model="llama3.2:1b",
            candidate_models=["llama3.2:1b", "qwen2.5:3b"],
            routing_policy=RoutingPolicy.UTILITY_OPTIMAL,
            queue_policy=QueuePolicy.AGING_SJF_KV,
            priority=2,
            prompt="Define NVML in one sentence.",
            max_new_tokens=64,
            kv_dtype=KVDtype.Q8_0,
            dry_run=True,
            simulated_hold_seconds=0.10,
        ),
    },
    {
        "scenario": "5_extreme_context_oom_guard",
        "delay_s": 0.11,
        "payload": RouteRequestPayload(
            preferred_model="qwen2.5:3b",
            candidate_models=["qwen2.5:3b", "llama3.2:1b"],
            routing_policy=RoutingPolicy.STRICT,
            queue_policy=QueuePolicy.AGING_SJF_KV,
            priority=5,
            prompt="Analyze long-context KV cache scaling limits across batch_size=32.",
            max_new_tokens=8192,
            kv_dtype=KVDtype.FP32,
            batch_size=32,
            allow_queuing=False,
            dry_run=True,
            simulated_hold_seconds=0.0,
        ),
    },
]


async def _run_single(item: Dict[str, Any]) -> Dict[str, Any]:
    await asyncio.sleep(float(item["delay_s"]))
    resp = await admission_controller.route_and_execute(item["payload"])
    sel_eval = next(
        (c for c in resp.candidate_evaluations if c.model_name == resp.selected_model),
        resp.candidate_evaluations[0] if resp.candidate_evaluations else None,
    )
    return {
        "scenario": item["scenario"],
        "request_id": resp.request_id,
        "outcome": resp.outcome.value,
        "admitted": resp.admitted,
        "requested_model": resp.requested_model,
        "selected_model": resp.selected_model,
        "routing_policy": resp.routing_policy.value,
        "queue_policy": resp.queue_policy.value,
        "priority": resp.priority,
        "prompt_tier": resp.prompt_analysis.tier.value if resp.prompt_analysis else None,
        "complexity_score": resp.prompt_analysis.complexity_score if resp.prompt_analysis else None,
        "queued": resp.queued,
        "queue_wait_ms": resp.queue_wait_ms,
        "total_utility_score": sel_eval.total_utility_score if sel_eval else None,
        "incremental_cold_load_mib": sel_eval.incremental_cold_load_mib if sel_eval else None,
        "adjusted_kv_cache_mib": sel_eval.adjusted_kv_cache_mib if sel_eval else None,
        "total_incremental_vram_mib": sel_eval.total_incremental_vram_mib if sel_eval else None,
        "active_requests_at_admission": resp.router_state_at_admission.active_requests_count,
        "in_flight_reserved_mib_at_admission": resp.router_state_at_admission.total_in_flight_reserved_mib,
        "effective_allocatable_vram_mib": resp.router_state_at_admission.effective_allocatable_vram_mib,
        "decision_reason": resp.decision_reason,
    }


async def run_phase2_benchmark(output_dir: Path) -> Dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    ts_slug = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    gpu_monitor.initialize()
    try:
        tasks = [asyncio.create_task(_run_single(item)) for item in WORKLOAD_BURST]
        records = await asyncio.gather(*tasks)
        final_state = await admission_controller.get_router_state()
    finally:
        gpu_monitor.shutdown()

    json_path = output_dir / f"prem_phase2_routing_{ts_slug}.json"
    csv_path = output_dir / f"prem_phase2_routing_{ts_slug}.csv"

    artifact = {
        "benchmark_timestamp_utc": ts_slug,
        "phase": "Phase 2: Predictive Resource and Memory-Aware Routing",
        "final_router_state": final_state.model_dump(mode="json"),
        "records": records,
    }

    with json_path.open("w", encoding="utf-8") as jf:
        json.dump(artifact, jf, indent=2)

    if records:
        with csv_path.open("w", newline="", encoding="utf-8") as cf:
            writer = csv.DictWriter(cf, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)

    return {"json": json_path, "csv": csv_path}


if __name__ == "__main__":
    out_dir = PROJECT_ROOT / "experiments" / "results"
    paths = asyncio.run(run_phase2_benchmark(out_dir))
    print(f"Phase 2 JSON report written to: {paths['json']}")
    print(f"Phase 2 CSV report written to:  {paths['csv']}")