"""
Unit and concurrency tests for Phase 2 Virtual VRAM Ledger, Multi-Objective Selector,
Fallback Routing, OOM Ceiling Protection, and Deterministic AGING_SJF_KV Scheduler.
"""

import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.routing.admission_controller import PredictiveAdmissionController
from app.routing.memory_ledger import VirtualVRAMLedger
from app.routing.model_selector import PromptComplexityAnalyzer, predictive_model_selector
from app.routing.scheduler import PredictiveRequestScheduler
from app.schemas.request import (
    GPUTelemetry,
    HeadDimSource,
    MetadataSource,
    ModelArchMetadata,
    KVDtype,
    TokenizerResult,
    TokenizerStatus,
)
from app.schemas.routing import (
    AdmissionOutcome,
    PromptComplexityTier,
    QueuePolicy,
    RouteRequestPayload,
    RoutingPolicy,
)


def _mock_gpu(free_mib: float = 5273.3, total_mib: float = 6144.0) -> GPUTelemetry:
    used_mib = total_mib - free_mib
    return GPUTelemetry(
        available=True,
        device_index=0,
        device_name="NVIDIA GeForce RTX 3050 6GB Laptop GPU",
        total_vram_bytes=int(total_mib * 1024 * 1024),
        used_vram_bytes=int(used_mib * 1024 * 1024),
        free_vram_bytes=int(free_mib * 1024 * 1024),
        total_vram_mib=total_mib,
        used_vram_mib=used_mib,
        free_vram_mib=free_mib,
        gpu_utilization_pct=10.0,
        temperature_celsius=48,
        timestamp_utc=datetime.now(timezone.utc),
    )


def _mock_arch(model_name: str) -> ModelArchMetadata:
    if "llama" in model_name:
        return ModelArchMetadata(
            metadata_available=True,
            metadata_source=MetadataSource.OLLAMA_API_SHOW,
            architecture_family="llama",
            num_hidden_layers=16,
            num_attention_heads=32,
            num_key_value_heads=8,
            hidden_size=2048,
            head_dim=64,
            head_dim_source=HeadDimSource.EXPLICIT_OLLAMA_METADATA,
            context_length=131072,
            weight_quantization_level="Q8_0",
        )
    return ModelArchMetadata(
        metadata_available=True,
        metadata_source=MetadataSource.OLLAMA_API_SHOW,
        architecture_family="qwen2",
        num_hidden_layers=36,
        num_attention_heads=16,
        num_key_value_heads=2,
        hidden_size=2048,
        head_dim=128,
        head_dim_source=HeadDimSource.DERIVED_HIDDEN_DIV_ATTN_HEADS,
        context_length=32768,
        weight_quantization_level="Q4_K_M",
    )


def test_prompt_complexity_analyzer_tiers() -> None:
    """Checks that simple prompts map to LIGHTWEIGHT and code/math prompts map to COMPLEX."""
    light = PromptComplexityAnalyzer.analyze("Hello world", prompt_tokens=4, max_new_tokens=32)
    assert light.tier == PromptComplexityTier.LIGHTWEIGHT

    comp = PromptComplexityAnalyzer.analyze(
        "Compare and contrast GQA and derive the O(n) matrix equation:\n```python\ndef attn(): pass\n```",
        prompt_tokens=400,
        max_new_tokens=1024,
    )
    assert comp.tier == PromptComplexityTier.COMPLEX
    assert "code_syntax" in comp.structural_markers_found
    assert "math_derivation" in comp.structural_markers_found


def test_cold_weight_deduplication_in_ledger() -> None:
    """Ensures concurrent requests to the same cold model do not double-charge static weights."""
    ledger = VirtualVRAMLedger(max_concurrent=4, safety_margin_mib=512.0)
    assert ledger.has_pending_cold_load_unlocked("qwen2.5:3b") is False

    ledger.acquire_lease_unlocked(
        request_id="req1",
        model_name="qwen2.5:3b",
        prompt_tokens=100,
        max_new_tokens=200,
        reserved_cold_weights_mib=2150.0,
        reserved_kv_mib=10.5,
        reserved_workspace_mib=96.0,
        priority=5,
    )
    assert ledger.has_pending_cold_load_unlocked("qwen2.5:3b") is True


@pytest.mark.asyncio
async def test_fallback_downgrade_when_preferred_cold_model_exceeds_free_vram() -> None:
    """
    Simulates tight VRAM (2100 MiB free -> 1588 MiB allocatable after 512 MiB safety margin).
    Cold qwen2.5:3b (~2150 MiB weights + KV + ws) cannot fit, so PREFERRED_WITH_FALLBACK
    must automatically downgrade to cold llama3.2:1b (~1320 MiB weights + KV + ws).
    """
    ledger = VirtualVRAMLedger(max_concurrent=2, safety_margin_mib=512.0)
    scheduler = PredictiveRequestScheduler(ledger=ledger)
    controller = PredictiveAdmissionController(
        ledger=ledger, scheduler=scheduler, selector=predictive_model_selector
    )
    mock_tok = TokenizerResult(
        status=TokenizerStatus.EXACT_HF, tokenizer_identifier="mock/tok", prompt_tokens=32
    )

    with patch(
        "app.routing.model_selector.tokenizer_profiler.count_prompt_tokens", return_value=mock_tok
    ), patch(
        "app.routing.model_selector.model_profiler.get_model_metadata", side_effect=_mock_arch
    ), patch(
        "app.routing.admission_controller.gpu_monitor.get_telemetry",
        return_value=_mock_gpu(free_mib=2100.0),
    ), patch.object(
        controller, "_discover_ollama_residency", new=AsyncMock(return_value=({}, {}))
    ):
        payload = RouteRequestPayload(
            preferred_model="qwen2.5:3b",
            candidate_models=["qwen2.5:3b", "llama3.2:1b"],
            routing_policy=RoutingPolicy.PREFERRED_WITH_FALLBACK,
            prompt="Summarize KV cache memory scaling.",
            max_new_tokens=128,
            dry_run=True,
        )
        res = await controller.route_and_execute(payload)

        assert res.admitted is True
        assert res.outcome == AdmissionOutcome.FALLBACK_MODEL_ADMITTED
        assert res.selected_model == "llama3.2:1b"


@pytest.mark.asyncio
async def test_hardware_ceiling_oom_rejection() -> None:
    """Verifies a request demanding >5632 MiB KV cache on a 6144 MiB GPU is rejected immediately."""
    ledger = VirtualVRAMLedger(max_concurrent=2, safety_margin_mib=512.0)
    scheduler = PredictiveRequestScheduler(ledger=ledger)
    controller = PredictiveAdmissionController(
        ledger=ledger, scheduler=scheduler, selector=predictive_model_selector
    )
    mock_tok = TokenizerResult(
        status=TokenizerStatus.EXACT_HF, tokenizer_identifier="mock/tok", prompt_tokens=64
    )

    with patch(
        "app.routing.model_selector.tokenizer_profiler.count_prompt_tokens", return_value=mock_tok
    ), patch(
        "app.routing.model_selector.model_profiler.get_model_metadata", side_effect=_mock_arch
    ), patch(
        "app.routing.admission_controller.gpu_monitor.get_telemetry",
        return_value=_mock_gpu(free_mib=5273.3),
    ), patch.object(
        controller,
        "_discover_ollama_residency",
        new=AsyncMock(return_value=({"qwen2.5:3b": 2150.0}, {})),
    ):
        payload = RouteRequestPayload(
            preferred_model="qwen2.5:3b",
            routing_policy=RoutingPolicy.STRICT,
            prompt="Extreme batch FP32 stress test.",
            max_new_tokens=8192,
            kv_dtype=KVDtype.FP32,
            batch_size=32,
            dry_run=True,
        )
        res = await controller.route_and_execute(payload)

        assert res.admitted is False
        assert res.outcome == AdmissionOutcome.REJECTED_HARDWARE_CEILING_EXCEEDED
        assert res.selected_model is None


@pytest.mark.asyncio
async def test_aging_sjf_kv_scheduler_orders_small_job_ahead_of_large_job() -> None:
    """
    With max_concurrent=1:
    - REQ_A occupies the single GPU slot.
    - REQ_B (4096 tokens, priority=8) enters the queue first.
    - REQ_C (64 tokens, priority=2) enters the queue second.
    When REQ_A finishes, AGING_SJF_KV must wake REQ_C BEFORE REQ_B.
    """
    ledger = VirtualVRAMLedger(max_concurrent=1, max_queue_size=8, safety_margin_mib=512.0)
    scheduler = PredictiveRequestScheduler(ledger=ledger)
    controller = PredictiveAdmissionController(
        ledger=ledger, scheduler=scheduler, selector=predictive_model_selector
    )

    execution_order: list[str] = []
    req_a_acquired = asyncio.Event()
    release_req_a = asyncio.Event()
    orig_execute = controller.executor.execute_generate

    async def tracked_execute(
        *,
        model_name: str,
        prompt: str,
        max_new_tokens: int,
        dry_run: bool = False,
        simulated_hold_seconds: float = 0.0,
    ):
        execution_order.append(prompt)
        if prompt == "REQ_A_HOLDER":
            req_a_acquired.set()
            await release_req_a.wait()
        return await orig_execute(
            model_name=model_name,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            dry_run=dry_run,
            simulated_hold_seconds=simulated_hold_seconds,
        )

    mock_tok = TokenizerResult(
        status=TokenizerStatus.EXACT_HF, tokenizer_identifier="mock/tok", prompt_tokens=32
    )
    mock_sys = MagicMock(ram_usage_pct=50.0)

    with patch(
        "app.routing.model_selector.tokenizer_profiler.count_prompt_tokens", return_value=mock_tok
    ), patch(
        "app.routing.model_selector.model_profiler.get_model_metadata", side_effect=_mock_arch
    ), patch(
        "app.routing.admission_controller.gpu_monitor.get_telemetry",
        return_value=_mock_gpu(free_mib=5273.3),
    ), patch(
        "app.routing.admission_controller.system_monitor.get_system_resources",
        return_value=mock_sys,
    ), patch.object(
        controller,
        "_discover_ollama_residency",
        new=AsyncMock(return_value=({"qwen2.5:3b": 2150.0, "llama3.2:1b": 1320.0}, {})),
    ), patch.object(
        controller.executor, "execute_generate", side_effect=tracked_execute
    ):
        req_a = RouteRequestPayload(
            preferred_model="qwen2.5:3b",
            routing_policy=RoutingPolicy.STRICT,
            prompt="REQ_A_HOLDER",
            max_new_tokens=128,
            dry_run=True,
            simulated_hold_seconds=0.0,
        )
        req_b_large = RouteRequestPayload(
            preferred_model="qwen2.5:3b",
            routing_policy=RoutingPolicy.STRICT,
            queue_policy=QueuePolicy.AGING_SJF_KV,
            priority=8,
            prompt="REQ_B_LARGE",
            max_new_tokens=4096,
            dry_run=True,
            simulated_hold_seconds=0.01,
        )
        req_c_small = RouteRequestPayload(
            preferred_model="llama3.2:1b",
            routing_policy=RoutingPolicy.STRICT,
            queue_policy=QueuePolicy.AGING_SJF_KV,
            priority=2,
            prompt="REQ_C_SMALL_FAST",
            max_new_tokens=64,
            dry_run=True,
            simulated_hold_seconds=0.01,
        )

        # 1. Start REQ_A and wait until it deterministically holds the single GPU slot
        t_a = asyncio.create_task(controller.route_and_execute(req_a))
        await asyncio.wait_for(req_a_acquired.wait(), timeout=2.0)

        # 2. Enqueue REQ_B (large) first and wait until it is parked in the scheduler
        t_b = asyncio.create_task(controller.route_and_execute(req_b_large))
        while len(scheduler._tickets) < 1:
            await asyncio.sleep(0.005)

        # 3. Enqueue REQ_C (small, high priority) second and wait until both are queued
        t_c = asyncio.create_task(controller.route_and_execute(req_c_small))
        while len(scheduler._tickets) < 2:
            await asyncio.sleep(0.005)

        # 4. Release REQ_A so AGING_SJF_KV must choose between REQ_B and REQ_C
        release_req_a.set()

        res_a, res_b, res_c = await asyncio.gather(t_a, t_b, t_c)

        assert res_a.outcome == AdmissionOutcome.ADMITTED_IMMEDIATELY
        assert res_b.outcome == AdmissionOutcome.QUEUED_AND_ADMITTED
        assert res_c.outcome == AdmissionOutcome.QUEUED_AND_ADMITTED
        assert execution_order == ["REQ_A_HOLDER", "REQ_C_SMALL_FAST", "REQ_B_LARGE"]


def test_router_state_endpoint() -> None:
    """Verifies GET /router/state returns an empty, valid ledger snapshot at idle."""
    client = TestClient(app)
    resp = client.get("/router/state")
    assert resp.status_code == 200
    body = resp.json()
    assert body["active_requests_count"] == 0
    assert body["queued_requests_count"] == 0
    assert body["vram_safety_margin_mib"] == 512.0