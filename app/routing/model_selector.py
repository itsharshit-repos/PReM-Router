"""
Multi-Objective Model Selector and Prompt Complexity Analyzer for PReM-Router Phase 2.

Design highlight:
    Candidate evaluation is split into two stages:
    1. `profile_candidates_unlocked()`: Runs exact tokenization and Ollama metadata lookups
       OUTSIDE the global ledger lock so I/O never delays other requests.
    2. `score_candidates_locked()`: Runs pure math in microseconds INSIDE the ledger lock
       against the freshest NVML telemetry and in-flight reservations.
"""

from dataclasses import dataclass
import re
from typing import Dict, List, Optional, Tuple
from app.core.config import KNOWN_MODEL_ARCHITECTURES, settings
from app.estimation.kv_cache_estimator import evaluate_request_kv_cache
from app.profiling.model_profiler import model_profiler
from app.profiling.tokenizer_profiler import tokenizer_profiler
from app.routing.memory_ledger import KV_BLOCK_SCALE_OVERHEAD, VirtualVRAMLedger
from app.schemas.request import (
    GPUTelemetry,
    KVCacheEstimateResult,
    KVDtype,
    ModelArchMetadata,
    TokenizerResult,
)
from app.schemas.routing import (
    CandidateScoreBreakdown,
    PromptComplexityAnalysis,
    PromptComplexityTier,
)

# Regex heuristics identifying prompts that benefit strongly from larger reasoning models
COMPLEXITY_PATTERNS: Dict[str, re.Pattern] = {
    "code_syntax": re.compile(
        r"(```|def\s+\w+|class\s+\w+|import\s+\w+|function\s*\(|SELECT\s+.*FROM)",
        re.IGNORECASE,
    ),
    "math_derivation": re.compile(
        r"(\\frac|\\sum|equation|prove|derive|theorem|matrix|integral|complexity|O\(n)",
        re.IGNORECASE,
    ),
    "deep_analysis": re.compile(
        r"(compare and contrast|architectural|trade-offs|step-by-step|comprehensive|critique|benchmark)",
        re.IGNORECASE,
    ),
}


@dataclass
class RawCandidateProfile:
    """I/O-derived profiling artifacts collected before entering the ledger critical section."""
    model_name: str
    tokenizer: TokenizerResult
    metadata: ModelArchMetadata
    kv_estimate: KVCacheEstimateResult
    warnings: List[str]


@dataclass
class EvaluatedCandidateModel:
    """Complete candidate profile paired with its live memory & utility score breakdown."""
    model_name: str
    tokenizer: TokenizerResult
    metadata: ModelArchMetadata
    kv_estimate: KVCacheEstimateResult
    score_breakdown: CandidateScoreBreakdown
    warnings: List[str]


class PromptComplexityAnalyzer:
    """Classifies prompts into LIGHTWEIGHT, STANDARD, or COMPLEX tiers deterministically."""

    @staticmethod
    def analyze(prompt: str, prompt_tokens: int, max_new_tokens: int) -> PromptComplexityAnalysis:
        markers = [name for name, pat in COMPLEXITY_PATTERNS.items() if pat.search(prompt)]

        # Weighted blend of input length, requested output length, and analytical/code markers
        length_factor = min(1.0, prompt_tokens / 512.0)
        horizon_factor = min(1.0, max_new_tokens / 1024.0)
        marker_factor = min(0.55, len(markers) * 0.22)

        score = round(min(1.0, 0.35 * length_factor + 0.30 * horizon_factor + marker_factor), 4)

        if score >= 0.55:
            tier = PromptComplexityTier.COMPLEX
        elif score >= 0.25:
            tier = PromptComplexityTier.STANDARD
        else:
            tier = PromptComplexityTier.LIGHTWEIGHT

        return PromptComplexityAnalysis(
            tier=tier,
            complexity_score=score,
            prompt_tokens=prompt_tokens,
            max_new_tokens=max_new_tokens,
            structural_markers_found=markers,
        )


class PredictiveModelSelector:
    """
    Scores candidate models using the multi-objective utility function:
        U(m, r) = w_q * S_quality(m, C_prompt) + w_w * S_warm(m)
                  - w_p * P_vram(r, m) - w_k * R_kv(m)
    """

    @staticmethod
    def _lookup_static_weights_and_prior(
        model_name: str, reported_disk_mib: Optional[float]
    ) -> Tuple[float, float]:
        """Returns (estimated_cold_weights_vram_mib, base_quality_prior)."""
        norm = model_name.strip().lower()
        for prefix, spec in KNOWN_MODEL_ARCHITECTURES.items():
            if norm.startswith(prefix):
                if reported_disk_mib and reported_disk_mib > 0:
                    return round(reported_disk_mib * settings.cold_model_graph_multiplier, 2), spec.base_quality_prior
                return spec.estimated_weights_vram_mib, spec.base_quality_prior

        if reported_disk_mib and reported_disk_mib > 0:
            return round(reported_disk_mib * settings.cold_model_graph_multiplier, 2), 0.75
        return 1600.0, 0.75

    @staticmethod
    def _compute_quality_affinity(
        base_prior: float, complexity: PromptComplexityAnalysis
    ) -> float:
        """
        Maps a model's capability prior to the prompt's complexity tier:
        - LIGHTWEIGHT: Smaller models (Llama 1B) are nearly as effective as larger ones,
          letting VRAM savings and warmth bonuses steer simple prompts to the 1B model.
        - COMPLEX: Amplifies the capability advantage of larger models (Qwen 3B).
        """
        c = complexity.complexity_score
        if complexity.tier == PromptComplexityTier.LIGHTWEIGHT:
            return round(min(1.0, 0.78 + 0.22 * base_prior), 4)
        if complexity.tier == PromptComplexityTier.STANDARD:
            return round(min(1.0, 0.40 * (1.0 - c) + base_prior * (0.60 + 0.40 * c)), 4)
        return round(min(1.0, base_prior ** 1.35), 4)

    def profile_candidates_unlocked(
        self,
        *,
        candidate_names: List[str],
        prompt: str,
        max_new_tokens: int,
        kv_dtype: Optional[KVDtype],
        batch_size: int,
        gpu_snapshot: GPUTelemetry,
    ) -> Tuple[Optional[PromptComplexityAnalysis], List[RawCandidateProfile]]:
        """
        Stage 1 (Unlocked): Runs tokenization, Ollama /api/show metadata parsing, and Phase 1
        KV-cache math. Safe to execute in a worker thread without blocking the ledger lock.
        """
        profiles: List[RawCandidateProfile] = []
        complexity: Optional[PromptComplexityAnalysis] = None

        for model_name in candidate_names:
            warnings: List[str] = []
            tok = tokenizer_profiler.count_prompt_tokens(model_name=model_name, prompt=prompt)
            if tok.error:
                warnings.append(tok.error)

            if complexity is None and tok.prompt_tokens is not None:
                complexity = PromptComplexityAnalyzer.analyze(
                    prompt=prompt,
                    prompt_tokens=tok.prompt_tokens,
                    max_new_tokens=max_new_tokens,
                )

            arch = model_profiler.get_model_metadata(model_name)
            warnings.extend(arch.warnings)

            kv_est, kv_warn = evaluate_request_kv_cache(
                arch=arch,
                prompt_tokens=tok.prompt_tokens,
                max_new_tokens=max_new_tokens,
                declared_kv_dtype=kv_dtype,
                batch_size=batch_size,
                gpu_telemetry=gpu_snapshot,
            )
            warnings.extend(kv_warn)

            profiles.append(
                RawCandidateProfile(
                    model_name=model_name,
                    tokenizer=tok,
                    metadata=arch,
                    kv_estimate=kv_est,
                    warnings=list(dict.fromkeys(warnings)),
                )
            )

        return complexity, profiles

    def score_candidates_locked(
        self,
        *,
        raw_profiles: List[RawCandidateProfile],
        complexity: Optional[PromptComplexityAnalysis],
        max_new_tokens: int,
        gpu: GPUTelemetry,
        ledger: VirtualVRAMLedger,
        warm_models_map: Dict[str, Optional[float]],
        disk_size_map: Dict[str, Optional[float]],
    ) -> List[EvaluatedCandidateModel]:
        """
        Stage 2 (Locked): Pure arithmetic scoring against live NVML telemetry and ledger leases.
        Caller must hold `ledger.lock`.
        """
        evaluated: List[EvaluatedCandidateModel] = []
        _, _, _, _, effective_allocatable_mib = ledger.compute_budget_unlocked(gpu)

        for raw in raw_profiles:
            is_warm = raw.model_name in warm_models_map
            pending_cold = ledger.has_pending_cold_load_unlocked(raw.model_name)
            static_w_mib, base_prior = self._lookup_static_weights_and_prior(
                raw.model_name, disk_size_map.get(raw.model_name)
            )
            if is_warm and warm_models_map.get(raw.model_name):
                static_w_mib = float(warm_models_map[raw.model_name] or static_w_mib)

            # Charge static weight footprint ONLY if model is neither loaded nor already loading
            incremental_cold_mib = 0.0 if (is_warm or pending_cold) else static_w_mib

            if not raw.kv_estimate.estimation_possible or raw.kv_estimate.total_predicted_kv_mib is None:
                breakdown = CandidateScoreBreakdown(
                    model_name=raw.model_name,
                    profiling_valid=False,
                    currently_warm_in_vram=is_warm,
                    pending_cold_load_in_flight=pending_cold,
                    static_weights_vram_mib=static_w_mib,
                    incremental_cold_load_mib=incremental_cold_mib,
                    exact_kv_cache_mib=0.0,
                    block_scale_overhead_factor=1.0,
                    adjusted_kv_cache_mib=0.0,
                    stream_workspace_mib=ledger.workspace_overhead_mib,
                    total_incremental_vram_mib=incremental_cold_mib + ledger.workspace_overhead_mib,
                    fits_hardware_ceiling=False,
                    fits_immediate_allocatable_vram=False,
                    quality_affinity_score=0.0,
                    warmth_bonus_score=1.0 if is_warm else 0.0,
                    vram_pressure_penalty=2.0,
                    kv_rate_penalty=1.0,
                    total_utility_score=-999.0,
                    rejection_or_wait_reason=raw.kv_estimate.unsupported_reason or "Profiling unavailable",
                )
                evaluated.append(
                    EvaluatedCandidateModel(
                        model_name=raw.model_name,
                        tokenizer=raw.tokenizer,
                        metadata=raw.metadata,
                        kv_estimate=raw.kv_estimate,
                        score_breakdown=breakdown,
                        warnings=raw.warnings,
                    )
                )
                continue

            exact_kv_mib = float(raw.kv_estimate.total_predicted_kv_mib)
            scale_factor = round(KV_BLOCK_SCALE_OVERHEAD.get(raw.kv_estimate.kv_dtype, 1.0), 4)
            adjusted_kv_mib = round(exact_kv_mib * scale_factor, 4)
            ws_mib = ledger.workspace_overhead_mib
            total_inc_mib = round(incremental_cold_mib + adjusted_kv_mib + ws_mib, 4)

            fits_ceiling, ceiling_reason = ledger.check_hardware_ceiling(
                incremental_cold_mib, adjusted_kv_mib, ws_mib, gpu
            )
            fits_now, now_reason = ledger.can_admit_immediately_unlocked(
                incremental_cold_mib, adjusted_kv_mib, ws_mib, gpu
            )

            eff_comp = complexity or PromptComplexityAnalysis(
                tier=PromptComplexityTier.STANDARD,
                complexity_score=0.40,
                prompt_tokens=int(raw.tokenizer.prompt_tokens or 1),
                max_new_tokens=max_new_tokens,
                structural_markers_found=[],
            )

            s_quality = self._compute_quality_affinity(base_prior, eff_comp)
            s_warm = 1.0 if (is_warm or pending_cold) else 0.0

            if effective_allocatable_mib is not None and effective_allocatable_mib > 0:
                p_vram = round(min(2.0, max(0.0, total_inc_mib / effective_allocatable_mib)), 4)
            elif effective_allocatable_mib is not None and effective_allocatable_mib <= 0:
                p_vram = 2.0
            else:
                p_vram = round(min(2.0, total_inc_mib / 4096.0), 4)

            # Normalize per-token KV cost against a 64 KiB/token reference scale
            per_tok_bytes = float(raw.kv_estimate.per_token_kv_bytes or 32768)
            r_kv = round(min(1.5, per_tok_bytes / 65536.0), 4)

            utility = round(
                settings.utility_weight_quality * s_quality
                + settings.utility_weight_warmth * s_warm
                - settings.utility_weight_vram_pressure * p_vram
                - settings.utility_weight_kv_rate * r_kv,
                4,
            )

            reason_note: Optional[str] = None
            if not fits_ceiling:
                reason_note = ceiling_reason
            elif not fits_now:
                reason_note = now_reason

            breakdown = CandidateScoreBreakdown(
                model_name=raw.model_name,
                profiling_valid=True,
                currently_warm_in_vram=is_warm,
                pending_cold_load_in_flight=pending_cold,
                static_weights_vram_mib=static_w_mib,
                incremental_cold_load_mib=incremental_cold_mib,
                exact_kv_cache_mib=exact_kv_mib,
                block_scale_overhead_factor=scale_factor,
                adjusted_kv_cache_mib=adjusted_kv_mib,
                stream_workspace_mib=ws_mib,
                total_incremental_vram_mib=total_inc_mib,
                fits_hardware_ceiling=fits_ceiling,
                fits_immediate_allocatable_vram=fits_now,
                quality_affinity_score=s_quality,
                warmth_bonus_score=s_warm,
                vram_pressure_penalty=p_vram,
                kv_rate_penalty=r_kv,
                total_utility_score=utility,
                rejection_or_wait_reason=reason_note,
            )

            evaluated.append(
                EvaluatedCandidateModel(
                    model_name=raw.model_name,
                    tokenizer=raw.tokenizer,
                    metadata=raw.metadata,
                    kv_estimate=raw.kv_estimate,
                    score_breakdown=breakdown,
                    warnings=raw.warnings,
                )
            )

        return evaluated


predictive_model_selector = PredictiveModelSelector()