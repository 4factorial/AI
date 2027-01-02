"""Check the retrieval assumptions using synthetic vectors in a test DB."""

import os

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict


@pytest.mark.integration
def test_bge_cosine_ranking():
    dsn = os.getenv("TEST_DATABASE_URL")
    if not dsn:
        if os.getenv("GITHUB_ACTIONS") == "true":
            pytest.fail("CI requires TEST_DATABASE_URL")
        pytest.skip("Set TEST_DATABASE_URL for local pgvector tests")
    params = conninfo_to_dict(dsn)
    assert params.get("host") in {"127.0.0.1", "localhost"}
    assert params.get("dbname") == "ai_test"
    query = [1.0, 0.0] + [0.0] * 1022
    other = [0.0, 1.0] + [0.0] * 1022
    with (
        psycopg.connect(dsn, connect_timeout=5) as db,
        db.transaction(force_rollback=True),
    ):
        db.execute("CREATE EXTENSION IF NOT EXISTS vector")
        db.execute("CREATE TEMP TABLE chunks (id int, embedding vector(1024))")
        with db.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO chunks VALUES (%s, %s::vector)",
                [(1, str(other)), (2, str(query))],
            )
        rows = db.execute(
            "SELECT id FROM chunks ORDER BY embedding <=> %s::vector",
            (str(query),),
        ).fetchall()
        assert rows == [(2,), (1,)]
