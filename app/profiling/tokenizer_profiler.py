"""
Exact tokenizer profiling module backed by Hugging Face `AutoTokenizer`.
Tries the configured primary repository first, then falls back to un-gated exact mirrors
if a gated repository returns HTTP 401/403. Strictly prohibits character-count heuristics.
"""

from typing import Any, Dict, List, Optional
from app.core.config import (
    UNGATED_TOKENIZER_FALLBACKS,
    fingerprint_prompt,
    logger,
    settings,
)
from app.schemas.request import TokenizerResult, TokenizerStatus

try:
    from transformers import AutoTokenizer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    AutoTokenizer = None  # type: ignore
    TRANSFORMERS_AVAILABLE = False


class TokenizerProfiler:
    """Loads and caches exact tokenizers in memory so repeated requests pay zero disk/network cost."""

    def __init__(self) -> None:
        self._cache: Dict[str, Any] = {}

    @staticmethod
    def resolve_candidate_tokenizer_ids(
        model_name: str, override: Optional[str] = None
    ) -> List[str]:
        """Builds an ordered list of exact tokenizer repos: explicit override -> primary -> mirrors."""
        candidates: List[str] = []
        if override and override.strip():
            candidates.append(override.strip())

        normalized = model_name.strip()
        if normalized in settings.tokenizer_map:
            primary = settings.tokenizer_map[normalized]
            if primary not in candidates:
                candidates.append(primary)

        lower_name = normalized.lower()
        for key, repo_id in settings.tokenizer_map.items():
            if lower_name.startswith(key.lower()) and repo_id not in candidates:
                candidates.append(repo_id)

        # Append un-gated exact mirrors in case the user runs a shell without PREM_HF_TOKEN
        for family_prefix, mirrors in UNGATED_TOKENIZER_FALLBACKS.items():
            if lower_name.startswith(family_prefix):
                for mirror in mirrors:
                    if mirror not in candidates:
                        candidates.append(mirror)

        if "/" in normalized and ":" not in normalized and normalized not in candidates:
            candidates.append(normalized)

        return candidates

    def count_prompt_tokens(
        self,
        model_name: str,
        prompt: str,
        tokenizer_override: Optional[str] = None,
    ) -> TokenizerResult:
        """Returns the exact token count or an explicit UNAVAILABLE/ERROR status."""
        if not prompt:
            return TokenizerResult(
                status=TokenizerStatus.ERROR,
                tokenizer_identifier=None,
                prompt_tokens=None,
                error="Prompt must be a non-empty string.",
            )

        if not TRANSFORMERS_AVAILABLE or AutoTokenizer is None:
            return TokenizerResult(
                status=TokenizerStatus.UNAVAILABLE,
                tokenizer_identifier=None,
                prompt_tokens=None,
                error="Hugging Face 'transformers' library is not installed; exact tokenization unavailable.",
            )

        candidate_ids = self.resolve_candidate_tokenizer_ids(model_name, tokenizer_override)
        if not candidate_ids:
            return TokenizerResult(
                status=TokenizerStatus.UNAVAILABLE,
                tokenizer_identifier=None,
                prompt_tokens=None,
                error=(
                    f"No exact tokenizer mapping configured for '{model_name}'. "
                    "Character-count approximations are disabled by policy."
                ),
            )

        errors: List[str] = []
        for tokenizer_id in candidate_ids:
            try:
                if tokenizer_id not in self._cache:
                    logger.info(
                        "Loading exact Hugging Face tokenizer '%s' (local_files_only=%s)",
                        tokenizer_id,
                        settings.tokenizer_local_files_only,
                    )
                    self._cache[tokenizer_id] = AutoTokenizer.from_pretrained(
                        tokenizer_id,
                        token=settings.hf_token,
                        local_files_only=settings.tokenizer_local_files_only,
                        trust_remote_code=False,
                    )

                tokenizer = self._cache[tokenizer_id]
                encoded = tokenizer.encode(prompt, add_special_tokens=True)
                token_count = len(encoded)

                logger.info(
                    "Tokenized prompt %s with '%s' -> %d tokens",
                    fingerprint_prompt(prompt),
                    tokenizer_id,
                    token_count,
                )
                return TokenizerResult(
                    status=TokenizerStatus.EXACT_HF,
                    tokenizer_identifier=tokenizer_id,
                    prompt_tokens=token_count,
                    error=None,
                )
            except Exception as exc:
                first_line = str(exc).splitlines()[0] if str(exc) else repr(exc)
                errors.append(f"[{tokenizer_id}: {first_line}]")
                logger.warning(
                    "Tokenizer candidate '%s' failed for '%s': %s",
                    tokenizer_id,
                    model_name,
                    first_line,
                )

        return TokenizerResult(
            status=TokenizerStatus.UNAVAILABLE,
            tokenizer_identifier=candidate_ids[0],
            prompt_tokens=None,
            error=f"All exact tokenizer candidates failed for '{model_name}': " + "; ".join(errors),
        )


tokenizer_profiler = TokenizerProfiler()