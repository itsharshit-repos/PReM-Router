"""
Asynchronous Ollama generation client for requests admitted by PReM-Router Phase 2.
"""

import asyncio
from typing import Optional
import httpx
from app.core.config import logger, settings
from app.schemas.routing import InferenceExecutionSummary


class OllamaExecutor:
    """Executes admitted inference requests on the local Ollama server (or simulates in dry_run mode)."""

    def __init__(
        self,
        base_url: str = settings.ollama_base_url,
        timeout_seconds: float = settings.ollama_inference_timeout_seconds,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    async def execute_generate(
        self,
        *,
        model_name: str,
        prompt: str,
        max_new_tokens: int,
        dry_run: bool = False,
        simulated_hold_seconds: float = 0.0,
    ) -> InferenceExecutionSummary:
        """
        Dispatches a non-streaming request to Ollama `/api/generate` with `num_predict=max_new_tokens`.
        When `dry_run=True`, skips Ollama and optionally sleeps for `simulated_hold_seconds`
        so we can benchmark concurrent queue behavior deterministically.
        """
        if dry_run:
            if simulated_hold_seconds > 0.0:
                await asyncio.sleep(simulated_hold_seconds)
            return InferenceExecutionSummary(
                executed=False,
                dry_run=True,
                response_text="[DRY_RUN: Admission & virtual VRAM lease verified; Ollama inference skipped.]",
                total_duration_ms=round(simulated_hold_seconds * 1000.0, 2),
            )

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.post(
                    f"{self.base_url}/api/generate",
                    json={
                        "model": model_name,
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "num_predict": max_new_tokens,
                        },
                    },
                )
                if resp.status_code != 200:
                    err = f"Ollama /api/generate returned HTTP {resp.status_code}: {resp.text[:200]}"
                    logger.warning(err)
                    return InferenceExecutionSummary(executed=False, dry_run=False, error=err)

                data = resp.json()
                total_ns: Optional[int] = data.get("total_duration")
                load_ns: Optional[int] = data.get("load_duration")
                eval_ns: Optional[int] = data.get("eval_duration")
                eval_count: Optional[int] = data.get("eval_count")

                # Compute actual decoding throughput (tokens/sec) from Ollama's nanosecond timers
                tps: Optional[float] = None
                if isinstance(eval_count, int) and isinstance(eval_ns, int) and eval_ns > 0:
                    tps = round(eval_count / (eval_ns / 1e9), 2)

                return InferenceExecutionSummary(
                    executed=True,
                    dry_run=False,
                    response_text=data.get("response"),
                    actual_prompt_eval_count=data.get("prompt_eval_count"),
                    actual_eval_count=eval_count,
                    total_duration_ms=round(total_ns / 1e6, 2) if isinstance(total_ns, int) else None,
                    load_duration_ms=round(load_ns / 1e6, 2) if isinstance(load_ns, int) else None,
                    eval_duration_ms=round(eval_ns / 1e6, 2) if isinstance(eval_ns, int) else None,
                    tokens_per_second=tps,
                    error=None,
                )

        except Exception as exc:
            err_msg = f"Ollama inference error for '{model_name}': {str(exc)}"
            logger.error(err_msg)
            return InferenceExecutionSummary(executed=False, dry_run=False, error=err_msg)


ollama_executor = OllamaExecutor()