from collections.abc import Iterator
from datetime import datetime
from decimal import Decimal

import pytest
from sqlalchemy import Numeric, create_engine, event
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.database.connection import Base
from app.models.banking import Account, AuditLog, Beneficiary, Transaction, User


@pytest.fixture
def db_session() -> Iterator[Session]:
    test_engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(test_engine, "connect")
    def enable_foreign_keys(dbapi_connection: object, _connection_record: object) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(test_engine)
    try:
        with Session(test_engine) as session:
            yield session
    finally:
        Base.metadata.drop_all(test_engine)
        test_engine.dispose()


def test_creates_models_and_relationships(db_session: Session) -> None:
    user = User(
        full_name="Test User",
        email="test@example.com",
        hashed_password="hashed-value",
    )
    account = Account(
        account_number="1234567890",
        account_type="checking",
        balance=Decimal("250.75"),
        user=user,
    )
    transaction = Transaction(
        transaction_type="credit",
        amount=Decimal("25.50"),
        account=account,
    )
    beneficiary = Beneficiary(
        name="Beneficiary",
        account_number="0987654321",
        bank_name="Example Bank",
        ifsc_code="EXAM0001234",
        user=user,
    )
    audit_log = AuditLog(action="test action", user=user)

    db_session.add_all([user, account, transaction, beneficiary, audit_log])
    db_session.flush()

    assert account.user is user
    assert user.accounts == [account]
    assert account.transactions == [transaction]
    assert transaction.account is account
    assert user.beneficiaries == [beneficiary]
    assert beneficiary.user is user
    assert user.audit_logs == [audit_log]
    assert audit_log.user is user


@pytest.mark.parametrize(
    "model",
    [User, Account, Transaction, Beneficiary, AuditLog],
)
def test_required_fields_reject_empty_models(
    db_session: Session,
    model: type[Base],
) -> None:
    db_session.add(model())

    with pytest.raises(IntegrityError):
        db_session.flush()


def test_email_must_be_unique(db_session: Session) -> None:
    db_session.add_all(
        [
            User(full_name="First", email="same@example.com", hashed_password="hash"),
            User(full_name="Second", email="same@example.com", hashed_password="hash"),
        ]
    )

    with pytest.raises(IntegrityError):
        db_session.flush()


def test_account_number_must_be_unique(db_session: Session) -> None:
    user = User(full_name="Test User", email="test@example.com", hashed_password="hash")
    db_session.add(user)
    db_session.flush()
    db_session.add_all(
        [
            Account(account_number="1234567890", account_type="checking", user=user),
            Account(account_number="1234567890", account_type="savings", user=user),
        ]
    )

    with pytest.raises(IntegrityError):
        db_session.flush()


def test_foreign_keys_reject_missing_user(db_session: Session) -> None:
    db_session.add(
        Account(
            account_number="1234567890",
            account_type="checking",
            user_id=9999,
        )
    )

    with pytest.raises(IntegrityError):
        db_session.flush()


def test_money_uses_decimal_and_numeric_precision(db_session: Session) -> None:
    balance_type = Account.__table__.c.balance.type
    amount_type = Transaction.__table__.c.amount.type
    assert isinstance(balance_type, Numeric)
    assert isinstance(amount_type, Numeric)
    assert (balance_type.precision, balance_type.scale) == (15, 2)
    assert (amount_type.precision, amount_type.scale) == (15, 2)

    user = User(full_name="Test User", email="test@example.com", hashed_password="hash")
    account = Account(
        account_number="1234567890",
        account_type="checking",
        balance=Decimal("1234.56"),
        user=user,
    )
    transaction = Transaction(
        transaction_type="debit",
        amount=Decimal("12.34"),
        account=account,
    )
    db_session.add_all([user, account, transaction])
    db_session.flush()
    db_session.refresh(account)
    db_session.refresh(transaction)

    assert isinstance(account.balance, Decimal)
    assert isinstance(transaction.amount, Decimal)
    assert account.balance == Decimal("1234.56")
    assert transaction.amount == Decimal("12.34")


def test_python_defaults_apply_on_insert(db_session: Session) -> None:
    user = User(full_name="Test User", email="test@example.com", hashed_password="hash")
    account = Account(
        account_number="1234567890",
        account_type="checking",
        user=user,
    )
    transaction = Transaction(transaction_type="credit", amount=Decimal("1.00"), account=account)
    db_session.add_all([user, account, transaction])
    db_session.flush()

    assert user.is_active is True
    assert isinstance(user.created_at, datetime)
    assert account.balance == Decimal("0.00")
    assert account.currency == "INR"
    assert account.is_active is True
    assert transaction.status == "completed"
    assert isinstance(transaction.created_at, datetime)
