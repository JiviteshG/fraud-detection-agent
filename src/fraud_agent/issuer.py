"""Client for the card issuer. The issuer here is simulated, but the failure modes are real ones."""

from psycopg_pool import ConnectionPool


class IssuerUnavailable(Exception):
    """A temporary failure. We don't know whether the request was applied, so retry the same key."""


class Issuer:
    def __init__(self, pool: ConnectionPool):
        self._pool = pool

    def block_card(self, customer_id: str, idempotency_key: str) -> dict:
        with self._pool.connection() as conn:
            conn.execute(
                "INSERT INTO issuer.requests (idempotency_key) VALUES (%s)", (idempotency_key,)
            )
            created = conn.execute(
                "INSERT INTO issuer.blocks (idempotency_key, customer_id) VALUES (%s, %s) "
                "ON CONFLICT (idempotency_key) DO NOTHING RETURNING idempotency_key",
                (idempotency_key, customer_id),
            ).fetchone()
        return {"idempotency_key": idempotency_key, "already_blocked": created is None}
