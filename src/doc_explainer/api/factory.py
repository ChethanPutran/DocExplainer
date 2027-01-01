"""Build the real system from the server's own config (the UI no longer does this)."""
from __future__ import annotations
import logging

from doc_explainer.config import BackendConfig, LLMConfig
from doc_explainer.config.bootstrap import ensure_default_configs

from .http_log import setup_http_logging
from .settings import ApiSettings

logger = logging.getLogger(__name__)


def llm_kwargs(llm: LLMConfig) -> dict:
    """Keyword arguments every LLM wrapper is created with, from the server's LLM config."""
    return {
        "temperature": llm.temperature, "max_tokens": llm.max_tokens, "max_tokens_cap": llm.max_tokens_cap,
        "token_growth": llm.token_growth, "token_retries": llm.token_retries, "timeout": llm.timeout,
        "requests_per_minute": llm.requests_per_minute,
        "min_request_interval_seconds": llm.min_request_interval_seconds,
        "rate_limit_retries": llm.rate_limit_retries,
        **({"reasoning_level": llm.reasoning_level} if llm.reasoning_level else {}),
        **llm.client_kwargs(),  # e.g. AIRouter's key and endpoint
    }


def _online_embedder(llm: LLMConfig, embeddings):
    """None for the local model; else a builder of the provider's embedder. It is checked now, so a missing key stops the start with a
    sentence instead of the first search failing (the local model is never used in its place)."""
    if embeddings.where == "local":
        return None
    if embeddings.where != "online":
        raise ValueError(f"embeddings.where is {embeddings.where!r}; use local or online")
    from .embeddings import online_embedder
    provider = embeddings.online_provider or llm.provider
    online_embedder(llm, provider, embeddings.online_model)
    return lambda ledger: online_embedder(llm, provider, embeddings.online_model, ledger)


def build_system(settings: ApiSettings):
    """The real system, from the server's own config. Heavy: loads the embedding model on first use."""
    from doc_explainer.config.logger import rotating_file, setup_logging
    from doc_explainer.orchestrator import SystemConfig, build_system as _build
    from doc_explainer.orchestrator.modelwright import HttpModelStudio

    if not (settings.llm_config_path and settings.backend_config_path):
        try:  # first run: create the (commented) override files in ~/.doc_explainer/config
            ensure_default_configs()
        except OSError:
            logger.warning("Could not create the config files; using the packaged defaults")

    llm = LLMConfig.load(settings.llm_config_path)          # packaged defaults <- user file <- environment
    backend = BackendConfig.load(settings.backend_config_path)
    llm.validate(require_key=False)              # without a key the service starts, and says so (D29)
    if llm.missing_key:
        logger.warning("%s", llm.missing_key)
    backend.validate()
    try:
        setup_logging(backend)
        setup_http_logging(backend.http_log_file, rotating_file(backend.http_log_file, backend.logging))
    except Exception:
        logger.exception("Could not apply the logging configuration")

    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return _build(SystemConfig(
        data_dir=settings.data_dir / "system", llm_provider=llm.provider, llm_model=llm.resolved_model,
        llm_kwargs=llm_kwargs(llm), llm_vision_model=llm.resolved_vision_model, llm_missing=llm.missing_key,
        embedding_model=backend.embeddings.model, embedding_check_for_updates=backend.embeddings.check_for_updates,
        embedding_engine=backend.embeddings.engine,
        online_embedder=_online_embedder(llm, backend.embeddings), ocr_where=backend.ocr.where,
        knowledge_enabled=backend.knowledge_graph.enabled, learner=backend.learner, review=backend.review, lab=backend.lab, synthesis=backend.synthesis, research=backend.research),
        studio=HttpModelStudio.from_config(backend.modelwright))
