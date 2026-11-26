import sqlite3
from collections.abc import Iterator
from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.core import security
from app.core.config import Settings
from app.database.connection import Base, get_db
from app.main import app
from app.models.banking import (
    Account,
    AuditLog,
    FinancialOperation,
    Transaction,
    User,
)

TEST_JWT_SECRET = "test-only-banking-signing-key-not-for-production"
TEST_PASSWORD = "Strong-banking-test-password-2026!"


@pytest.fixture
def banking_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[TestClient, Engine]]:
    test_engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(test_engine, "connect")
    def enable_foreign_keys(
        dbapi_connection: sqlite3.Connection,
        _: object,
    ) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(test_engine)

    def override_get_db() -> Iterator[Session]:
        with Session(test_engine) as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr(
        security,
        "settings",
        SimpleNamespace(jwt_secret_key=SecretStr(TEST_JWT_SECRET)),
    )

    try:
        with TestClient(app) as client:
            yield client, test_engine
    finally:
        app.dependency_overrides.pop(get_db, None)
        Base.metadata.drop_all(test_engine)
        test_engine.dispose()


def register_and_login(
    client: TestClient,
    email: str = "owner@example.com",
) -> str:
    registration = client.post(
        "/auth/register",
        json={
            "full_name": "Account Owner",
            "email": email,
            "password": TEST_PASSWORD,
        },
    )
    assert registration.status_code == 201
    login = client.post(
        "/auth/login",
        json={"email": email, "password": TEST_PASSWORD},
    )
    assert login.status_code == 200
    return login.json()["access_token"]


def seed_account(
    test_engine: Engine,
    *,
    email: str,
    account_number: str,
    balance: Decimal,
) -> int:
    with Session(test_engine) as db:
        user = db.scalar(select(User).where(User.email == email))
        assert user is not None
        account = Account(
            user=user,
            account_number=account_number,
            account_type="checking",
            balance=balance,
        )
        db.add(account)
        db.commit()
        return account.id


def auth_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_account_reads_are_owner_scoped_and_mask_account_numbers(
    banking_environment: tuple[TestClient, Engine],
) -> None:
    client, test_engine = banking_environment
    owner_token = register_and_login(client)
    owner_account_id = seed_account(
        test_engine,
        email="owner@example.com",
        account_number="123456789012",
        balance=Decimal("125.50"),
    )
    register_and_login(client, "other@example.com")
    other_account_id = seed_account(
        test_engine,
        email="other@example.com",
        account_number="999988887777",
        balance=Decimal("700.00"),
    )

    listing = client.get("/banking/accounts", headers=auth_headers(owner_token))
    own_account = client.get(
        f"/banking/accounts/{owner_account_id}",
        headers=auth_headers(owner_token),
    )
    other_account = client.get(
        f"/banking/accounts/{other_account_id}",
        headers=auth_headers(owner_token),
    )

    assert listing.status_code == 200
    assert [item["id"] for item in listing.json()] == [owner_account_id]
    assert listing.json()[0]["account_number"] == "****9012"
    assert own_account.status_code == 200
    assert own_account.json()["balance"] == "125.50"
    assert "123456789012" not in own_account.text
    assert other_account.status_code == 404


def test_transaction_history_index_covers_account_timestamp_and_id() -> None:
    index = next(
        index
        for index in Transaction.__table__.indexes
        if index.name == "ix_transactions_account_id_created_at_id"
    )

    assert tuple(column.name for column in index.columns) == (
        "account_id",
        "created_at",
        "id",
    )


def test_sandbox_deposit_is_disabled_by_default(
    banking_environment: tuple[TestClient, Engine],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, test_engine = banking_environment
    token = register_and_login(client)
    account_id = seed_account(
        test_engine,
        email="owner@example.com",
        account_number="123456789012",
        balance=Decimal("0.00"),
    )
    monkeypatch.setattr(
        "app.routers.banking.settings",
        SimpleNamespace(app_env="development", allow_sandbox_deposits=False),
    )

    response = client.post(
        f"/banking/accounts/{account_id}/deposits",
        headers={
            **auth_headers(token),
            "Idempotency-Key": str(uuid4()),
        },
        json={"amount": "100.00"},
    )

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Deposits require a verified funding source."
    }


@pytest.mark.parametrize("app_env", ["development", "test"])
def test_sandbox_deposit_is_idempotent_and_logs_one_ledger_entry(
    banking_environment: tuple[TestClient, Engine],
    monkeypatch: pytest.MonkeyPatch,
    app_env: str,
) -> None:
    client, test_engine = banking_environment
    token = register_and_login(client)
    account_id = seed_account(
        test_engine,
        email="owner@example.com",
        account_number="123456789012",
        balance=Decimal("10.00"),
    )
    monkeypatch.setattr(
        "app.routers.banking.settings",
        SimpleNamespace(app_env=app_env, allow_sandbox_deposits=True),
    )
    key = str(uuid4())
    request = {
        "headers": {**auth_headers(token), "Idempotency-Key": key},
        "json": {"amount": "100.25", "description": "Sandbox top-up"},
    }

    first = client.post(
        f"/banking/accounts/{account_id}/deposits",
        **request,
    )
    replay = client.post(
        f"/banking/accounts/{account_id}/deposits",
        **request,
    )
    balance = client.get(
        f"/banking/accounts/{account_id}/balance",
        headers=auth_headers(token),
    )

    assert first.status_code == replay.status_code == 201
    assert first.json() == replay.json()
    assert balance.json()["balance"] == "110.25"
    with Session(test_engine) as db:
        assert db.scalar(select(func.count()).select_from(Transaction)) == 1
        assert db.scalar(select(func.count()).select_from(FinancialOperation)) == 1
        assert db.scalar(select(func.count()).select_from(AuditLog)) == 1


def test_sandbox_deposit_is_disabled_in_production_even_when_enabled(
    banking_environment: tuple[TestClient, Engine],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, test_engine = banking_environment
    token = register_and_login(client)
    account_id = seed_account(
        test_engine,
        email="owner@example.com",
        account_number="123456789012",
        balance=Decimal("0.00"),
    )
    monkeypatch.setattr(
        "app.routers.banking.settings",
        SimpleNamespace(app_env="production", allow_sandbox_deposits=True),
    )

    response = client.post(
        f"/banking/accounts/{account_id}/deposits",
        headers={
            **auth_headers(token),
            "Idempotency-Key": str(uuid4()),
        },
        json={"amount": "100.00"},
    )

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Deposits require a verified funding source."
    }


def test_missing_environment_configuration_defaults_to_production(
    banking_environment: tuple[TestClient, Engine],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, test_engine = banking_environment
    token = register_and_login(client)
    account_id = seed_account(
        test_engine,
        email="owner@example.com",
        account_number="123456789012",
        balance=Decimal("0.00"),
    )
    monkeypatch.delenv("APP_ENV", raising=False)
    monkeypatch.delenv("ALLOW_SANDBOX_DEPOSITS", raising=False)
    defaults = Settings(
        _env_file=None,
        database_url=SecretStr("sqlite+pysqlite:///:memory:"),
    )
    monkeypatch.setattr("app.routers.banking.settings", defaults)

    response = client.post(
        f"/banking/accounts/{account_id}/deposits",
        headers={
            **auth_headers(token),
            "Idempotency-Key": str(uuid4()),
        },
        json={"amount": "100.00"},
    )

    assert defaults.app_env == "production"
    assert defaults.allow_sandbox_deposits is False
    assert response.status_code == 503


def test_daily_limit_uses_bounded_india_day_and_captured_operation_time(
    banking_environment: tuple[TestClient, Engine],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, test_engine = banking_environment
    token = register_and_login(client)
    account_id = seed_account(
        test_engine,
        email="owner@example.com",
        account_number="123456789012",
        balance=Decimal("100.00"),
    )
    monkeypatch.setattr(
        "app.routers.banking.settings",
        SimpleNamespace(app_env="development", allow_sandbox_deposits=True),
    )

    captured_timestamp = datetime(2026, 11, 26, 18, 29, 59, tzinfo=timezone.utc)
    simulated_time = [captured_timestamp]
    timestamp_calls = 0

    def capture_timestamp() -> datetime:
        nonlocal timestamp_calls
        timestamp_calls += 1
        return simulated_time[0]

    monkeypatch.setattr(
        "app.services.banking._operation_timestamp",
        capture_timestamp,
    )
    with Session(test_engine) as db:
        user = db.scalar(select(User).where(User.email == "owner@example.com"))
        assert user is not None
        db.add_all(
            [
                FinancialOperation(
                    user_id=user.id,
                    idempotency_key=str(uuid4()),
                    request_hash="a" * 64,
                    operation_type="withdrawal",
                    status="completed",
                    amount=Decimal("50000.00"),
                    response_status=201,
                    response_body={"status": "completed"},
                    created_at=datetime(
                        2026, 11, 25, 18, 29, 59, 999999, tzinfo=timezone.utc
                    ),
                ),
                FinancialOperation(
                    user_id=user.id,
                    idempotency_key=str(uuid4()),
                    request_hash="b" * 64,
                    operation_type="withdrawal",
                    status="completed",
                    amount=Decimal("50000.00"),
                    response_status=201,
                    response_body={"status": "completed"},
                    created_at=datetime(
                        2026, 11, 26, 18, 30, tzinfo=timezone.utc
                    ),
                ),
            ]
        )
        db.commit()

    @event.listens_for(test_engine, "before_cursor_execute")
    def advance_clock_after_account_lookup(
        _: object,
        __: object,
        statement: str,
        ___: object,
        ____: object,
        _____: object,
    ) -> None:
        if "from accounts" in statement.lower():
            simulated_time[0] = datetime(
                2026, 11, 26, 18, 30, 1, tzinfo=timezone.utc
            )

    idempotency_key = str(uuid4())
    response = client.post(
        f"/banking/accounts/{account_id}/withdrawals",
        headers={
            **auth_headers(token),
            "Idempotency-Key": idempotency_key,
        },
        json={"amount": "1.00"},
    )

    assert response.status_code == 201
    assert timestamp_calls == 1
    assert simulated_time[0] > captured_timestamp
    with Session(test_engine) as db:
        operation = db.scalar(
            select(FinancialOperation).where(
                FinancialOperation.idempotency_key == idempotency_key
            )
        )
        assert operation is not None
        assert operation.created_at.replace(tzinfo=timezone.utc) == captured_timestamp


def test_withdrawal_at_india_midnight_uses_the_new_daily_window(
    banking_environment: tuple[TestClient, Engine],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, test_engine = banking_environment
    token = register_and_login(client)
    account_id = seed_account(
        test_engine,
        email="owner@example.com",
        account_number="123456789012",
        balance=Decimal("100.00"),
    )
    monkeypatch.setattr(
        "app.services.banking._operation_timestamp",
        lambda: datetime(2026, 11, 26, 18, 30, tzinfo=timezone.utc),
    )
    with Session(test_engine) as db:
        user = db.scalar(select(User).where(User.email == "owner@example.com"))
        assert user is not None
        db.add(
            FinancialOperation(
                user_id=user.id,
                idempotency_key=str(uuid4()),
                request_hash="c" * 64,
                operation_type="withdrawal",
                status="completed",
                amount=Decimal("50000.00"),
                response_status=201,
                response_body={"status": "completed"},
                created_at=datetime(
                    2026, 11, 26, 18, 29, 59, 999999, tzinfo=timezone.utc
                ),
            )
        )
        db.commit()

    response = client.post(
        f"/banking/accounts/{account_id}/withdrawals",
        headers={
            **auth_headers(token),
            "Idempotency-Key": str(uuid4()),
        },
        json={"amount": "1.00"},
    )

    assert response.status_code == 201


def test_deposit_amount_and_daily_limits_are_enforced(
    banking_environment: tuple[TestClient, Engine],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, test_engine = banking_environment
    token = register_and_login(client)
    account_id = seed_account(
        test_engine,
        email="owner@example.com",
        account_number="123456789012",
        balance=Decimal("0.00"),
    )
    monkeypatch.setattr(
        "app.routers.banking.settings",
        SimpleNamespace(app_env="development", allow_sandbox_deposits=True),
    )

    def deposit(amount: str) -> object:
        return client.post(
            f"/banking/accounts/{account_id}/deposits",
            headers={
                **auth_headers(token),
                "Idempotency-Key": str(uuid4()),
            },
            json={"amount": amount},
        )

    above_per_operation = deposit("100000.01")
    first = deposit("100000.00")
    second = deposit("100000.00")
    above_daily = deposit("1.00")

    assert above_per_operation.status_code == 422
    assert first.status_code == second.status_code == 201
    assert above_daily.status_code == 409
    assert above_daily.json() == {"detail": "Daily operation limit exceeded."}
    with Session(test_engine) as db:
        account = db.get(Account, account_id)
        assert account is not None
        assert account.balance == Decimal("200000.00")


def test_idempotency_key_cannot_be_reused_for_another_request(
    banking_environment: tuple[TestClient, Engine],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, test_engine = banking_environment
    token = register_and_login(client)
    account_id = seed_account(
        test_engine,
        email="owner@example.com",
        account_number="123456789012",
        balance=Decimal("0.00"),
    )
    monkeypatch.setattr(
        "app.routers.banking.settings",
        SimpleNamespace(app_env="development", allow_sandbox_deposits=True),
    )
    key = str(uuid4())
    headers = {**auth_headers(token), "Idempotency-Key": key}

    first = client.post(
        f"/banking/accounts/{account_id}/deposits",
        headers=headers,
        json={"amount": "20.00"},
    )
    conflict = client.post(
        f"/banking/accounts/{account_id}/deposits",
        headers=headers,
        json={"amount": "21.00"},
    )

    assert first.status_code == 201
    assert conflict.status_code == 409
    with Session(test_engine) as db:
        account = db.get(Account, account_id)
        assert account is not None
        assert account.balance == Decimal("20.00")


def test_withdrawal_rejects_insufficient_funds_and_replays_rejection(
    banking_environment: tuple[TestClient, Engine],
) -> None:
    client, test_engine = banking_environment
    token = register_and_login(client)
    account_id = seed_account(
        test_engine,
        email="owner@example.com",
        account_number="123456789012",
        balance=Decimal("5.00"),
    )
    request = {
        "headers": {
            **auth_headers(token),
            "Idempotency-Key": str(uuid4()),
        },
        "json": {"amount": "6.00"},
    }

    first = client.post(
        f"/banking/accounts/{account_id}/withdrawals",
        **request,
    )
    replay = client.post(
        f"/banking/accounts/{account_id}/withdrawals",
        **request,
    )

    assert first.status_code == replay.status_code == 409
    assert first.json() == replay.json() == {"detail": "Insufficient funds."}
    with Session(test_engine) as db:
        account = db.get(Account, account_id)
        assert account is not None
        assert account.balance == Decimal("5.00")
        assert db.scalar(select(func.count()).select_from(Transaction)) == 0
        operation = db.scalar(select(FinancialOperation))
        assert operation is not None
        assert operation.status == "rejected"


def test_withdrawal_updates_balance_and_records_transaction(
    banking_environment: tuple[TestClient, Engine],
) -> None:
    client, test_engine = banking_environment
    token = register_and_login(client)
    account_id = seed_account(
        test_engine,
        email="owner@example.com",
        account_number="123456789012",
        balance=Decimal("100.00"),
    )

    response = client.post(
        f"/banking/accounts/{account_id}/withdrawals",
        headers={
            **auth_headers(token),
            "Idempotency-Key": str(uuid4()),
        },
        json={"amount": "40.25"},
    )

    assert response.status_code == 201
    assert response.json()["source_balance"] == "59.75"
    with Session(test_engine) as db:
        transaction = db.scalar(select(Transaction))
        assert transaction is not None
        assert transaction.transaction_type == "withdrawal"
        assert transaction.amount == Decimal("40.25")


def test_transfer_is_atomic_and_creates_paired_ledger_entries(
    banking_environment: tuple[TestClient, Engine],
) -> None:
    client, test_engine = banking_environment
    token = register_and_login(client)
    source_id = seed_account(
        test_engine,
        email="owner@example.com",
        account_number="123456789012",
        balance=Decimal("100.00"),
    )
    destination_id = seed_account(
        test_engine,
        email="owner@example.com",
        account_number="123456789099",
        balance=Decimal("5.00"),
    )

    request = {
        "headers": {
            **auth_headers(token),
            "Idempotency-Key": str(uuid4()),
        },
        "json": {
            "source_account_id": source_id,
            "destination_account_id": destination_id,
            "amount": "25.50",
        },
    }
    response = client.post("/banking/transfers", **request)
    replay = client.post("/banking/transfers", **request)

    assert response.status_code == replay.status_code == 201
    assert response.json() == replay.json()
    body = response.json()
    assert body["source_balance"] == "74.50"
    assert body["destination_balance"] == "30.50"
    with Session(test_engine) as db:
        rows = db.scalars(
            select(Transaction).where(Transaction.operation_id == body["operation_id"])
        ).all()
        assert {row.transaction_type for row in rows} == {
            "transfer_out",
            "transfer_in",
        }
        assert len(rows) == 2
        assert {row.amount for row in rows} == {Decimal("25.50")}


def test_transfer_cannot_target_another_users_account(
    banking_environment: tuple[TestClient, Engine],
) -> None:
    client, test_engine = banking_environment
    owner_token = register_and_login(client)
    source_id = seed_account(
        test_engine,
        email="owner@example.com",
        account_number="123456789012",
        balance=Decimal("100.00"),
    )
    register_and_login(client, "other@example.com")
    other_account_id = seed_account(
        test_engine,
        email="other@example.com",
        account_number="999988887777",
        balance=Decimal("5.00"),
    )

    response = client.post(
        "/banking/transfers",
        headers={
            **auth_headers(owner_token),
            "Idempotency-Key": str(uuid4()),
        },
        json={
            "source_account_id": source_id,
            "destination_account_id": other_account_id,
            "amount": "25.00",
        },
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "Account not found."}
    with Session(test_engine) as db:
        source = db.get(Account, source_id)
        assert source is not None
        assert source.balance == Decimal("100.00")
        assert db.scalar(select(func.count()).select_from(Transaction)) == 0


def test_nonexistent_account_returns_404_and_replays_idempotent_failure(
    banking_environment: tuple[TestClient, Engine],
) -> None:
    client, test_engine = banking_environment
    token = register_and_login(client)
    key = str(uuid4())
    request = {
        "headers": {
            **auth_headers(token),
            "Idempotency-Key": key,
        },
        "json": {"amount": "10.00"},
    }

    first = client.post(
        "/banking/accounts/2147483647/withdrawals",
        **request,
    )
    replay = client.post(
        "/banking/accounts/2147483647/withdrawals",
        **request,
    )

    assert first.status_code == replay.status_code == 404
    assert first.json() == replay.json() == {"detail": "Account not found."}
    with Session(test_engine) as db:
        operation = db.scalar(select(FinancialOperation))
        assert operation is not None
        assert operation.status == "rejected"


def test_transfer_daily_limit_is_enforced(
    banking_environment: tuple[TestClient, Engine],
) -> None:
    client, test_engine = banking_environment
    token = register_and_login(client)
    source_id = seed_account(
        test_engine,
        email="owner@example.com",
        account_number="123456789012",
        balance=Decimal("200000.00"),
    )
    destination_id = seed_account(
        test_engine,
        email="owner@example.com",
        account_number="123456789099",
        balance=Decimal("0.00"),
    )

    def submit_transfer(amount: str) -> object:
        return client.post(
            "/banking/transfers",
            headers={
                **auth_headers(token),
                "Idempotency-Key": str(uuid4()),
            },
            json={
                "source_account_id": source_id,
                "destination_account_id": destination_id,
                "amount": amount,
            },
        )

    first = submit_transfer("50000.00")
    second = submit_transfer("50000.00")
    over_limit = submit_transfer("1.00")

    assert first.status_code == second.status_code == 201
    assert over_limit.status_code == 409
    assert over_limit.json() == {"detail": "Daily operation limit exceeded."}


def test_database_failure_rolls_back_balance_ledger_operation_and_audit(
    banking_environment: tuple[TestClient, Engine],
) -> None:
    client, test_engine = banking_environment
    token = register_and_login(client)
    account_id = seed_account(
        test_engine,
        email="owner@example.com",
        account_number="123456789012",
        balance=Decimal("100.00"),
    )

    def fail_before_insert(
        _: object,
        __: object,
        target: Transaction,
    ) -> None:
        raise SQLAlchemyError("forced test failure")

    event.listen(Transaction, "before_insert", fail_before_insert)
    try:
        with TestClient(app, raise_server_exceptions=False) as failing_client:
            response = failing_client.post(
                f"/banking/accounts/{account_id}/withdrawals",
                headers={
                    **auth_headers(token),
                    "Idempotency-Key": str(uuid4()),
                },
                json={"amount": "20.00"},
            )
    finally:
        event.remove(Transaction, "before_insert", fail_before_insert)

    assert response.status_code == 500
    assert response.text == "Internal Server Error"
    with Session(test_engine) as db:
        account = db.get(Account, account_id)
        assert account is not None
        assert account.balance == Decimal("100.00")
        assert db.scalar(select(func.count()).select_from(Transaction)) == 0
        assert db.scalar(select(func.count()).select_from(FinancialOperation)) == 0
        assert db.scalar(select(func.count()).select_from(AuditLog)) == 0


def test_amounts_must_be_decimal_strings_with_two_or_fewer_places(
    banking_environment: tuple[TestClient, Engine],
) -> None:
    client, test_engine = banking_environment
    token = register_and_login(client)
    account_id = seed_account(
        test_engine,
        email="owner@example.com",
        account_number="123456789012",
        balance=Decimal("10.00"),
    )

    float_amount = client.post(
        f"/banking/accounts/{account_id}/withdrawals",
        headers={
            **auth_headers(token),
            "Idempotency-Key": str(uuid4()),
        },
        json={"amount": 1.25},
    )
    fractional_amount = client.post(
        f"/banking/accounts/{account_id}/withdrawals",
        headers={
            **auth_headers(token),
            "Idempotency-Key": str(uuid4()),
        },
        json={"amount": "1.001"},
    )

    assert float_amount.status_code == fractional_amount.status_code == 422
    with Session(test_engine) as db:
        account = db.get(Account, account_id)
        assert account is not None
        assert account.balance == Decimal("10.00")


def test_transaction_history_is_paginated_and_owner_scoped(
    banking_environment: tuple[TestClient, Engine],
) -> None:
    client, test_engine = banking_environment
    token = register_and_login(client)
    account_id = seed_account(
        test_engine,
        email="owner@example.com",
        account_number="123456789012",
        balance=Decimal("0.00"),
    )
    with Session(test_engine) as db:
        account = db.get(Account, account_id)
        assert account is not None
        db.add_all(
            [
                Transaction(
                    account=account,
                    transaction_type="deposit",
                    amount=Decimal("1.00"),
                    status="completed",
                )
                for _ in range(3)
            ]
        )
        db.commit()

    response = client.get(
        f"/banking/accounts/{account_id}/transactions?page=1&page_size=2",
        headers=auth_headers(token),
    )

    assert response.status_code == 200
    assert response.json()["total"] == 3
    assert len(response.json()["items"]) == 2
    assert response.json()["page"] == 1
