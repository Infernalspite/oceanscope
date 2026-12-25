"""Checks the Docker services. Start them first: see docs/setup.md."""

import shutil
import subprocess
from pathlib import Path

import pytest
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ["docker", "compose", "--env-file", ".env", "-f", "deploy/docker-compose.yml"]

pytestmark = [
    pytest.mark.services,
    pytest.mark.skipif(
        shutil.which("docker") is None or not (ROOT / ".env").exists(),
        reason="needs Docker and a .env file",
    ),
]


def test_postgis_answers():
    import psycopg

    env = dotenv_values(ROOT / ".env")
    try:
        conn = psycopg.connect(
            host="127.0.0.1",
            port=int(env.get("POSTGRES_PORT", 5433)),
            dbname="oceanscope",
            user="oceanscope",
            password=env["POSTGRES_PASSWORD"],
            connect_timeout=5,
        )
    except psycopg.OperationalError as error:
        pytest.fail(f"database not reachable: {error}")
    with conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS postgis")
        metres = conn.execute(
            "SELECT ST_Distance('POINT(70 10)'::geography, 'POINT(71 10)'::geography)"
        ).fetchone()[0]
    assert 108_000 < metres < 111_000


def test_processing_container_regrids():
    result = subprocess.run(
        COMPOSE + ["run", "--rm", "processing", "python", "processing/smoke_test.py"],
        cwd=ROOT,
        capture_output=True,
        check=False,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
