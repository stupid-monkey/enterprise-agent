"""Upgrade the configured PostgreSQL memory schema before starting the API."""

import os

from app.api.pg_user_memories import PgUserMemoryRepository


def main() -> None:
    dsn = os.getenv("MEMORY_DATABASE_URL", "").strip()
    if not dsn:
        raise SystemExit("MEMORY_DATABASE_URL_REQUIRED")
    repository = PgUserMemoryRepository(dsn, schema=os.getenv("MEMORY_SCHEMA", "memory"))
    try:
        repository.create_schema()
        repository.check_schema()
    finally:
        repository.close()
    print("Memory schema is ready")


if __name__ == "__main__":
    main()
