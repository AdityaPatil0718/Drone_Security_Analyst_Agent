from sqlalchemy import JSON, MetaData
from sqlalchemy.engine import URL, make_url
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

JsonType = JSON().with_variant(JSONB(), "postgresql")


class Base(DeclarativeBase):
    metadata = MetaData(
        naming_convention={
            "ix": "ix_%(table_name)s_%(column_0_name)s",
            "uq": "uq_%(table_name)s_%(column_0_name)s",
            "ck": "ck_%(table_name)s_%(constraint_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s",
            "pk": "pk_%(table_name)s",
        }
    )


def async_url(url: str) -> URL:
    """Accept the plain postgresql:// URL that hosts such as Render hand out."""
    parsed = make_url(url)
    if parsed.drivername in ("postgres", "postgresql"):
        parsed = parsed.set(drivername="postgresql+asyncpg")
    query = dict(parsed.query)
    if parsed.drivername == "postgresql+asyncpg" and "sslmode" in query:
        query["ssl"] = query.pop("sslmode")  # asyncpg's name for it
        parsed = parsed.set(query=query)
    return parsed


def create_database(url: str) -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(async_url(url), pool_pre_ping=True)
    return engine, async_sessionmaker(engine, expire_on_commit=False)
