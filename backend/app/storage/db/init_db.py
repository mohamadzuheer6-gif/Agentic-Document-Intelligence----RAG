"""Database initialization helpers."""

from sqlalchemy import text

from app.storage.db.models import Base
from app.storage.db.session import get_engine


async def init_database() -> None:
    """Create extension and tables for local bootstrap."""
    engine = get_engine()
    async with engine.begin() as connection:
        await connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await connection.run_sync(Base.metadata.create_all)
        # Hybrid lexical retrieval: GIN over chunk body FTS (expression matches LexicalRetriever SQL).
        await connection.execute(
            text(
                "CREATE INDEX IF NOT EXISTS idx_chunks_content_fts "
                "ON chunks USING gin (to_tsvector('simple', coalesce(content, '')))"
            )
        )
        # Idempotent upgrades for existing deployments (create_all does not alter legacy tables).
        await connection.execute(
            text(
                "ALTER TABLE online_eval_samples ADD COLUMN IF NOT EXISTS source_route VARCHAR(16) "
                "NOT NULL DEFAULT 'chat'"
            )
        )
        await connection.execute(
            text(
                "ALTER TABLE online_eval_samples ADD COLUMN IF NOT EXISTS retrieval_payload_json JSONB"
            )
        )
        # Benchmark tables: create_all does not add new columns to existing deployments.
        await connection.execute(
            text(
                "ALTER TABLE benchmark_runs ADD COLUMN IF NOT EXISTS summary_json JSONB NOT NULL DEFAULT '{}'::jsonb"
            )
        )
        await connection.execute(
            text("ALTER TABLE benchmark_runs ADD COLUMN IF NOT EXISTS completed_at TIMESTAMPTZ NULL")
        )
        _bench_case_alters = [
            "ALTER TABLE benchmark_case_results ADD COLUMN IF NOT EXISTS suite_row_pass BOOLEAN NOT NULL DEFAULT false",
            "ALTER TABLE benchmark_case_results ADD COLUMN IF NOT EXISTS retrieval_mode VARCHAR(32) NOT NULL DEFAULT 'isolated'",
            "ALTER TABLE benchmark_case_results ADD COLUMN IF NOT EXISTS retrieval_preview TEXT NOT NULL DEFAULT ''",
            "ALTER TABLE benchmark_case_results ADD COLUMN IF NOT EXISTS retrieval_payload_json JSONB NOT NULL DEFAULT '{}'::jsonb",
            "ALTER TABLE benchmark_case_results ADD COLUMN IF NOT EXISTS result_payload_json JSONB NOT NULL DEFAULT '{}'::jsonb",
            "ALTER TABLE benchmark_case_results ADD COLUMN IF NOT EXISTS citations_json JSONB NOT NULL DEFAULT '[]'::jsonb",
            "ALTER TABLE benchmark_case_results ADD COLUMN IF NOT EXISTS intent_reasoning TEXT NOT NULL DEFAULT ''",
            "ALTER TABLE benchmark_case_results ADD COLUMN IF NOT EXISTS judge_payload_json JSONB NOT NULL DEFAULT '{}'::jsonb",
            "ALTER TABLE benchmark_case_results ADD COLUMN IF NOT EXISTS usage_json JSONB NOT NULL DEFAULT '{}'::jsonb",
            "ALTER TABLE benchmark_case_results ADD COLUMN IF NOT EXISTS cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0",
            "ALTER TABLE benchmark_case_results ADD COLUMN IF NOT EXISTS failure_reasons_json JSONB NOT NULL DEFAULT '[]'::jsonb",
            (
                "ALTER TABLE benchmark_case_results ADD COLUMN IF NOT EXISTS created_at "
                "TIMESTAMPTZ NOT NULL DEFAULT NOW()"
            ),
            "ALTER TABLE benchmark_case_results ADD COLUMN IF NOT EXISTS classified_operation VARCHAR(64) NULL",
            "ALTER TABLE benchmark_case_results ADD COLUMN IF NOT EXISTS executed_operation VARCHAR(64) NULL",
            "ALTER TABLE benchmark_case_results ADD COLUMN IF NOT EXISTS intent_matches_expected BOOLEAN NULL",
        ]
        for stmt in _bench_case_alters:
            await connection.execute(text(stmt))
