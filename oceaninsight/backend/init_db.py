"""Create the database schema and seed the reference tables.

    python -m backend.init_db          # create / update tables and seed
    python -m backend.init_db --check  # only report the connection state

Safe to run repeatedly: tables are created only if missing and seeding is
idempotent.  No existing rows are modified or deleted.
"""
from __future__ import annotations

import argparse
import sys

from backend.config import get_settings
from backend.database import check_connection, init_db
from backend.services.storage import ensure_dirs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only verify the database connection")
    args = ap.parse_args()

    s = get_settings()
    engine = "SQLite" if s.is_sqlite else "MySQL"
    # never print the URL itself: it can contain a password
    target = s.path(s.sqlite_path) if s.is_sqlite else f"{s.mysql_user}@{s.mysql_host}:{s.mysql_port}/{s.mysql_database}"
    print(f"Database engine : {engine}")
    print(f"Target          : {target}")

    ok, message = check_connection()
    print(f"Connection      : {'OK' if ok else 'FAILED'} — {message}")
    if not ok:
        print("\nCheck OI_DB_ENGINE / OI_DATABASE_URL in your .env file.", file=sys.stderr)
        if not s.is_sqlite:
            print("For MySQL, make sure the server is running and the database exists:\n"
                  "  CREATE DATABASE oceaninsight CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;",
                  file=sys.stderr)
        return 1
    if args.check:
        return 0

    ensure_dirs()
    init_db()
    print("Schema          : created / up to date")
    print("Reference data  : seeded (organism classes, default analyst)")
    print("\nDone. Start the server with:  python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
