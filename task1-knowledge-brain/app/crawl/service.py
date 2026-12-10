from __future__ import annotations

from pathlib import Path

from app.config import Settings
from app.crawl.fetcher import PoliteFetcher
from app.crawl.sync import DailySyncService, SyncOutcome
from app.memory.embeddings import EmbeddingProvider
from app.memory.vision import (
    AnthropicVisionClient,
    FixtureVisionClient,
    VisionCaptioner,
    VisionClientProtocol,
)
from app.plumbing.llm_logger import LLMCallLogger
from app.plumbing.pricing import load_pricing
from app.plumbing.prompt_registry import PromptRegistry
from app.plumbing.spend_guard import SpendGuard


async def sync_knowledge_base(
    settings: Settings,
    *,
    embedder: EmbeddingProvider,
    sitemap_url: str | None = None,
    db_path: Path | None = None,
    images_dir: Path | None = None,
    resume: bool = False,
    revalidate_all: bool = False,
) -> SyncOutcome:
    """Run one guarded sync with the configured fetch, caption, spend, and embedding clients."""
    target_db = db_path or settings.kb_db_path
    target_images = images_dir or settings.images_dir
    target_sitemap = sitemap_url or settings.crawl_sitemap_url

    captioner: VisionCaptioner | None = None
    vision_client: VisionClientProtocol | None = None
    if settings.use_fixture_llm:
        vision_client = FixtureVisionClient()
    elif settings.anthropic_api_key.strip():
        vision_client = AnthropicVisionClient(
            api_key=settings.anthropic_api_key,
            timeout_s=settings.vision_timeout_s,
        )

    if vision_client is not None:
        pricing = load_pricing(settings.pricing_path)
        llm_logger = LLMCallLogger(settings.llm_log_db_path)
        await llm_logger.init_schema()
        captioner = VisionCaptioner(
            kb_db_path=target_db,
            client=vision_client,
            pricing=pricing,
            usd_inr=settings.usd_inr,
            llm_logger=llm_logger,
            spend_guard=SpendGuard(logger=llm_logger, max_spend_inr=settings.max_spend_inr),
            prompt_registry=PromptRegistry(settings.prompts_dir),
            model=settings.model_fast,
            concurrency=settings.vision_concurrency,
            max_attempts=settings.vision_max_attempts,
        )

    async with PoliteFetcher(
        contact_email=settings.crawl_contact_email,
        concurrency=settings.crawl_concurrency,
        min_delay_s=settings.crawl_min_delay_s,
        max_delay_s=settings.crawl_max_delay_s,
        max_attempts=settings.crawl_max_attempts,
        timeout_s=settings.crawl_timeout_s,
        kill_switch_path=settings.kill_switch_path,
    ) as fetcher:
        service = DailySyncService(
            db_path=target_db,
            images_dir=target_images,
            sitemap_url=target_sitemap,
            fetcher=fetcher,
            embedder=embedder,
            captioner=captioner,
            shrink_threshold=settings.sync_shrink_threshold,
            revalidate_threshold=settings.sync_revalidate_threshold,
            min_baseline_articles=settings.sync_min_baseline_articles,
        )
        return await service.run_sync(resume=resume, revalidate_all=revalidate_all)
