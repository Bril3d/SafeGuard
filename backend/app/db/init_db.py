"""Alembic migration runner and database initialization CLI."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Literal

from alembic import command
from alembic.config import Config

from backend.app.config import get_settings

_ALEMBIC_DIR = Path(__file__).resolve().parents[2] / "alembic"
_ALEMBIC_INI = Path(__file__).resolve().parents[3] / "alembic.ini"


def build_alembic_config(database_url: str) -> Config:
    """Build an Alembic Config pointed dynamically at the target database URL."""
    cfg = Config(str(_ALEMBIC_INI)) if _ALEMBIC_INI.exists() else Config()
    cfg.set_main_option("script_location", str(_ALEMBIC_DIR))
    cfg.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
    return cfg


def run_migrations(
    database_url: str | None = None,
    revision: str = "head",
    direction: Literal["upgrade", "downgrade"] = "upgrade",
) -> None:
    """Execute Alembic upgrade or downgrade against the configured database."""
    url = database_url or get_settings().resolved_database_url
    cfg = build_alembic_config(url)
    if direction == "downgrade":
        command.downgrade(cfg, revision)
    else:
        command.upgrade(cfg, revision)


def main() -> None:
    """CLI entrypoint for initializing or migrating the SafeGuard database."""
    parser = argparse.ArgumentParser(
        description="Initialize and migrate the SafeGuard application database."
    )
    parser.add_argument(
        "--database-url",
        default=None,
        help="Optional SQLAlchemy database URL override.",
    )
    parser.add_argument("--revision", default="head")
    parser.add_argument(
        "--direction", choices=("upgrade", "downgrade"), default="upgrade"
    )
    args = parser.parse_args()
    run_migrations(
        database_url=args.database_url,
        revision=args.revision,
        direction=args.direction,
    )
    print(f"Database migration ({args.direction} -> {args.revision}) complete.")


if __name__ == "__main__":
    main()
