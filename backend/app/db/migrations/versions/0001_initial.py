"""Initial schema (docs/DESIGN.md section 2).

Plain DDL on purpose: a migration must not change when app/db/models.py changes later.

Revision ID: 0001
Revises:
Create Date: 2027-01-01
"""

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

UPGRADE = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE games (
  id SERIAL PRIMARY KEY,
  steam_appid INT UNIQUE NOT NULL,
  name TEXT NOT NULL,
  slug TEXT UNIQUE NOT NULL
);

CREATE TABLE patches (
  id SERIAL PRIMARY KEY,
  game_id INT NOT NULL REFERENCES games(id),
  version TEXT NOT NULL,
  released_at TIMESTAMPTZ NOT NULL,
  source_url TEXT,
  UNIQUE (game_id, version)
);

CREATE TABLE reviews (
  review_id BIGINT PRIMARY KEY,
  game_id INT NOT NULL REFERENCES games(id),
  text TEXT NOT NULL,
  text_hash CHAR(64) NOT NULL,
  voted_up BOOLEAN NOT NULL,
  playtime_at_review_min INT,
  created_at TIMESTAMPTZ NOT NULL,
  updated_at TIMESTAMPTZ NOT NULL,
  patch_id INT REFERENCES patches(id) ON DELETE SET NULL,
  votes_helpful INT,
  sentiment_label TEXT CONSTRAINT ck_sentiment_label
    CHECK (sentiment_label IN ('negative','neutral','positive')),
  sentiment_score REAL,
  sentiment_model TEXT,
  embedding VECTOR(384),
  embedding_model TEXT,
  tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
  processed_at TIMESTAMPTZ,
  CONSTRAINT uq_reviews_game_text_hash UNIQUE (game_id, text_hash)
);
CREATE INDEX ix_reviews_embedding ON reviews USING hnsw (embedding vector_cosine_ops);
CREATE INDEX ix_reviews_tsv ON reviews USING gin (tsv);
CREATE INDEX ix_reviews_game_created ON reviews (game_id, created_at);
CREATE INDEX ix_reviews_game_patch ON reviews (game_id, patch_id);
CREATE INDEX ix_reviews_unprocessed ON reviews (review_id) WHERE processed_at IS NULL;

CREATE TABLE cluster_runs (
  id SERIAL PRIMARY KEY,
  game_id INT NOT NULL REFERENCES games(id),
  params JSONB,
  created_at TIMESTAMPTZ NOT NULL
);
CREATE TABLE clusters (
  id SERIAL PRIMARY KEY,
  run_id INT REFERENCES cluster_runs(id) ON DELETE CASCADE,
  label TEXT,
  top_terms TEXT[],
  size INT NOT NULL
);
CREATE TABLE cluster_members (
  cluster_id INT REFERENCES clusters(id) ON DELETE CASCADE,
  review_id BIGINT REFERENCES reviews(review_id) ON DELETE CASCADE,
  distance REAL,
  PRIMARY KEY (cluster_id, review_id)
);

CREATE TABLE agent_runs (
  id UUID PRIMARY KEY,
  created_at TIMESTAMPTZ NOT NULL,
  source TEXT NOT NULL,
  question TEXT NOT NULL,
  provider TEXT NOT NULL,
  model TEXT NOT NULL,
  verifier_on BOOLEAN NOT NULL DEFAULT FALSE,
  steps INT,
  prompt_tokens INT,
  completion_tokens INT,
  latency_ms INT,
  answer TEXT,
  citations JSONB,
  error TEXT
);
CREATE TABLE tool_calls (
  id BIGSERIAL PRIMARY KEY,
  run_id UUID REFERENCES agent_runs(id) ON DELETE CASCADE,
  step INT NOT NULL,
  tool TEXT NOT NULL,
  args JSONB,
  result_summary JSONB,
  latency_ms INT,
  error TEXT
);

CREATE TABLE reports (
  id UUID PRIMARY KEY,
  run_id UUID,
  game_id INT NOT NULL REFERENCES games(id),
  patch_from INT REFERENCES patches(id),
  patch_to INT REFERENCES patches(id),
  file_path TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL
);
CREATE TABLE sync_state (
  game_id INT PRIMARY KEY REFERENCES games(id),
  last_synced_at TIMESTAMPTZ,
  last_new INT,
  last_edited INT
);
CREATE TABLE answer_cache (
  question_hash CHAR(64),
  model TEXT,
  response JSONB NOT NULL,
  created_at TIMESTAMPTZ NOT NULL,
  PRIMARY KEY (question_hash, model)
);
CREATE TABLE llm_spend (
  day DATE,
  provider TEXT,
  tokens_in BIGINT NOT NULL DEFAULT 0,
  tokens_out BIGINT NOT NULL DEFAULT 0,
  est_cost_usd NUMERIC(10,4) NOT NULL DEFAULT 0,
  PRIMARY KEY (day, provider)
);
"""

DOWNGRADE = """
DROP TABLE IF EXISTS llm_spend, answer_cache, sync_state, reports, tool_calls, agent_runs,
  cluster_members, clusters, cluster_runs, reviews, patches, games CASCADE;
"""


def _run(script: str) -> None:
    # asyncpg uses prepared statements, which accept one command each.
    for stmt in (s.strip() for s in script.split(";")):
        if stmt:
            op.execute(stmt)


def upgrade() -> None:
    _run(UPGRADE)


def downgrade() -> None:
    _run(DOWNGRADE)
