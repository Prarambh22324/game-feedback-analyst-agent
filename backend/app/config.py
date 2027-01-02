"""Application settings, read from environment / .env.

Provider and model names live here (not in code) so the same build can run
against local Ollama or a hosted model for the public demo.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(REPO_ROOT / ".env", ".env"), env_file_encoding="utf-8", extra="ignore"
    )

    # Database
    database_url: str = "postgresql+asyncpg://gfa:gfa@localhost:5433/gfa"

    # LLM (used from the agent stage on)
    llm_provider: str = "ollama"  # ollama | gemini
    llm_model: str = "qwen3:8b"
    ollama_base_url: str = "http://localhost:11434"
    llm_num_ctx: int = 16000
    llm_temperature: float = 0.0
    gemini_api_key: str | None = None

    # Embeddings + sentiment (local, never the LLM)
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_dim: int = 384
    sentiment_model: str = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    ml_device: str = "cpu"  # keep CPU while the LLM holds the GPU
    ml_batch_size: int = 32

    # Limits
    max_reviews_per_llm_call: int = 15
    verify_citations: bool = True  # LLM judge checks each cited review supports its sentence

    # Tools
    search_mode: str = "semantic"  # semantic | keyword | hybrid; semantic won P@5 (eval/results)
    reports_dir: Path = REPO_ROOT / "reports_out"

    # API
    cors_origins: list[str] = ["http://localhost:5173"]
    max_concurrent_chats: int = 1  # one local GPU: queue chats instead of thrashing VRAM
    chat_queue_timeout_s: float = 30.0

    # Public demo (feature 5). Off locally; the hosted demo sets DEMO_MODE=true.
    demo_mode: bool = False
    demo_live_per_hour: int = 5  # live (model) questions per client per hour
    demo_global_live_per_hour: int = 60  # live questions per hour, all clients together
    demo_cheap_per_hour: int = 120  # cached replays and report builds per client per hour
    demo_daily_budget_usd: float = 1.0
    demo_daily_token_cap: int = 2_000_000  # backs up the dollar cap if prices are left at 0
    llm_price_in_per_mtok: float = 0.0  # USD per million prompt tokens, from the provider
    llm_price_out_per_mtok: float = 0.0
    answer_cache_ttl_hours: float = 168.0  # preloaded examples never expire
    trusted_proxy_hops: int = 0  # proxies in front that append X-Forwarded-For; 0 = ignore it

    # Review sync (feature 4)
    sync_interval_hours: float = 0.0  # 0 = no schedule; e.g. 6 syncs every 6 hours
    sync_max_pages: int | None = 50  # per game per run (100 reviews a page): a safety cap
    admin_token: str | None = None  # enables /api/admin/*; unset = those endpoints 404

    # Data paths
    data_dir: Path = REPO_ROOT / "data"

    # Steam fetcher
    steam_request_delay_s: float = 1.5
    steam_timeout_s: float = 30.0

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def demo_examples_path(self) -> Path:
        return self.data_dir / "demo" / "examples.json"


@lru_cache
def get_settings() -> Settings:
    return Settings()
