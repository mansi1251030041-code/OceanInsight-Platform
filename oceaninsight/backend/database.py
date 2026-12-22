"""Database engine and session management (SQLAlchemy 2.x).

* MySQL (PyMySQL) when ``OI_DB_ENGINE=mysql`` or ``OI_DATABASE_URL`` is set.
* SQLite (zero configuration) otherwise, so the platform runs out of the box.
"""
from __future__ import annotations

import logging
from collections.abc import Generator

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.config import get_settings

log = logging.getLogger("oceaninsight.db")


class Base(DeclarativeBase):
    pass


def _build_engine() -> Engine:
    settings = get_settings()
    url = settings.sqlalchemy_url
    if settings.is_sqlite:
        eng = create_engine(
            url,
            connect_args={"check_same_thread": False, "timeout": 30},
            pool_pre_ping=True,
        )

        @event.listens_for(eng, "connect")
        def _sqlite_pragmas(dbapi_conn, _record):  # pragma: no cover - trivial
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()

        return eng
    return create_engine(url, pool_pre_ping=True, pool_recycle=1800, future=True)


engine: Engine = _build_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency – one session per request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def check_connection() -> tuple[bool, str]:
    """Return (ok, message) for the health endpoint."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True, "connected"
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


def init_db() -> None:
    """Create tables (idempotent) and seed reference data."""
    from backend import models  # noqa: F401  (register models)
    from backend.services.seed import seed_reference_data

    Base.metadata.create_all(bind=engine)
    _add_missing_columns()
    with SessionLocal() as db:
        seed_reference_data(db)
    log.info("Database initialised (%s)", "sqlite" if get_settings().is_sqlite else "mysql")


def _add_missing_columns() -> None:
    """Additive schema migration: ALTER TABLE ... ADD COLUMN for model columns
    that an older database file does not have yet. Never drops or changes
    existing columns, so it is safe to run on every start."""
    from sqlalchemy import inspect

    insp = inspect(engine)
    existing_tables = set(insp.get_table_names())
    with engine.begin() as conn:
        for table in Base.metadata.sorted_tables:
            if table.name not in existing_tables:
                continue
            present = {c["name"] for c in insp.get_columns(table.name)}
            for col in table.columns:
                if col.name in present:
                    continue
                ddl = f"ALTER TABLE {table.name} ADD COLUMN {col.name} {col.type.compile(dialect=engine.dialect)}"
                if col.default is not None and getattr(col.default, "arg", None) is not None \
                        and not callable(col.default.arg):
                    v = col.default.arg
                    ddl += f" DEFAULT {repr(v) if isinstance(v, str) else (1 if v is True else 0 if v is False else v)}"
                conn.execute(text(ddl))
                log.info("Added column %s.%s", table.name, col.name)
    # indexes declared on the models but missing in the database (for example the
    # index of a column that was just added above)
    insp = inspect(engine)
    for table in Base.metadata.sorted_tables:
        if table.name not in existing_tables:
            continue
        have = {i["name"] for i in insp.get_indexes(table.name)}
        for index in table.indexes:
            if index.name and index.name not in have:
                index.create(bind=engine)
                log.info("Added index %s on %s", index.name, table.name)
