import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.orm import Session

from app.database.connection import Base
from app.models.banking import Account, FinancialOperation, Transaction, User
from app.services.banking import execute_operation


@pytest.fixture
def isolated_postgres_engine() -> Iterator[Engine]:
    database_url = os.getenv("BANKMIND_TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("BANKMIND_TEST_DATABASE_URL is not configured.")
    url = make_url(database_url)
    if url.drivername.split("+", maxsplit=1)[0] != "postgresql":
        pytest.fail("PostgreSQL integration tests require a PostgreSQL test URL.")
    if url.database != "bankmind_test":
        pytest.fail(
            "PostgreSQL integration tests require the dedicated bankmind_test database."
        )

    engine = create_engine(database_url, pool_size=5, max_overflow=5)
    schema = f"phase5_test_{uuid4().hex}"
    with engine.begin() as connection:
        connection.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
    engine.dispose()

    @event.listens_for(engine, "connect")
    def set_test_schema(dbapi_connection: object, _: object) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute(f'SET search_path TO "{schema}"')
        cursor.close()

    try:
        Base.metadata.create_all(engine)
        yield engine
    finally:
        Base.metadata.drop_all(engine)
        with engine.begin() as connection:
            connection.exec_driver_sql(f'DROP SCHEMA "{schema}" CASCADE')
        engine.dispose()


def _seed_account(engine: Engine, balance: Decimal) -> tuple[int, int]:
    with Session(engine) as db:
        user = User(
            full_name="Concurrency Test",
            email="concurrency@example.com",
            hashed_password="test-hash",
        )
        account = Account(
            user=user,
            account_number="555500001111",
            account_type="checking",
            balance=balance,
        )
        db.add(user)
        db.add(account)
        db.commit()
        return user.id, account.id


def _withdraw(
    engine: Engine,
    *,
    user_id: int,
    account_id: int,
    idempotency_key: str,
    amount: Decimal,
) -> tuple[int, dict[str, object]]:
    with Session(engine) as db:
        return execute_operation(
            db,
            user_id=user_id,
            idempotency_key=idempotency_key,
            operation_type="withdrawal",
            amount=amount,
            source_account_id=account_id,
            destination_account_id=None,
            description=None,
        )


def test_concurrent_retries_execute_withdrawal_once(
    isolated_postgres_engine: Engine,
) -> None:
    engine = isolated_postgres_engine
    user_id, account_id = _seed_account(engine, Decimal("100.00"))
    key = str(uuid4())

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(
            executor.map(
                lambda _: _withdraw(
                    engine,
                    user_id=user_id,
                    account_id=account_id,
                    idempotency_key=key,
                    amount=Decimal("25.00"),
                ),
                range(2),
            )
        )

    assert results[0] == results[1]
    with Session(engine) as db:
        account = db.get(Account, account_id)
        assert account is not None
        assert account.balance == Decimal("75.00")
        assert db.scalar(select(func.count()).select_from(Transaction)) == 1
        assert db.scalar(select(func.count()).select_from(FinancialOperation)) == 1


def test_concurrent_withdrawals_cannot_overdraw_account(
    isolated_postgres_engine: Engine,
) -> None:
    engine = isolated_postgres_engine
    user_id, account_id = _seed_account(engine, Decimal("50.00"))

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(
            executor.map(
                lambda key: _withdraw(
                    engine,
                    user_id=user_id,
                    account_id=account_id,
                    idempotency_key=str(key),
                    amount=Decimal("40.00"),
                ),
                (uuid4(), uuid4()),
            )
        )

    assert sorted(result[0] for result in results) == [201, 409]
    with Session(engine) as db:
        account = db.get(Account, account_id)
        assert account is not None
        assert account.balance == Decimal("10.00")
        assert db.scalar(
            select(func.count()).select_from(Transaction).where(
                Transaction.status == "completed"
            )
        ) == 1
        statuses = db.scalars(
            select(FinancialOperation.status).order_by(FinancialOperation.id)
        ).all()
        assert sorted(statuses) == ["completed", "rejected"]
