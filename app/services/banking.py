import hashlib
import json
from datetime import datetime, time, timedelta, timezone
from decimal import Decimal
from typing import Any, Literal
from zoneinfo import ZoneInfo

from fastapi import HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.models.banking import (
    Account,
    AuditLog,
    FinancialOperation,
    Transaction,
    User,
)

OperationType = Literal["deposit", "withdrawal", "transfer"]
INDIA_TIMEZONE = ZoneInfo("Asia/Kolkata")
MAX_ACCOUNT_BALANCE = Decimal("9999999999999.99")
DAILY_LIMITS = {
    "deposit": Decimal("200000.00"),
    "withdrawal": Decimal("50000.00"),
    "transfer": Decimal("100000.00"),
}
PER_OPERATION_LIMITS = {
    "deposit": Decimal("100000.00"),
    "withdrawal": Decimal("50000.00"),
    "transfer": Decimal("50000.00"),
}


def _request_hash(
    operation_type: OperationType,
    amount: Decimal,
    source_account_id: int | None,
    destination_account_id: int | None,
    description: str | None,
) -> str:
    canonical = json.dumps(
        {
            "operation_type": operation_type,
            "amount": format(amount, ".2f"),
            "source_account_id": source_account_id,
            "destination_account_id": destination_account_id,
            "description": description,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _operation_timestamp() -> datetime:
    return datetime.now(timezone.utc)


def _india_day_bounds(operation_timestamp: datetime) -> tuple[datetime, datetime]:
    local_date = operation_timestamp.astimezone(INDIA_TIMEZONE).date()
    local_start = datetime.combine(
        local_date,
        time.min,
        tzinfo=INDIA_TIMEZONE,
    )
    local_next_start = local_start + timedelta(days=1)
    return (
        local_start.astimezone(timezone.utc),
        local_next_start.astimezone(timezone.utc),
    )


def _replay_or_conflict(
    operation: FinancialOperation,
    request_hash: str,
) -> tuple[int, dict[str, Any]]:
    if operation.request_hash != request_hash:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Idempotency key was already used for a different request.",
        )
    if operation.response_status is None or operation.response_body is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Operation result is unavailable.",
        )
    return operation.response_status, operation.response_body


def _audit(
    user_id: int,
    action: str,
    operation: FinancialOperation,
) -> AuditLog:
    details = {
        "operation_id": operation.id,
        "operation_type": operation.operation_type,
        "source_account_id": operation.source_account_id,
        "destination_account_id": operation.destination_account_id,
        "amount": format(operation.amount, ".2f"),
    }
    return AuditLog(
        user_id=user_id,
        action=action,
        details=json.dumps(details, sort_keys=True),
    )


def _store_result(
    operation: FinancialOperation,
    response_status: int,
    response_body: dict[str, Any],
    operation_status: str,
) -> None:
    operation.status = operation_status
    operation.response_status = response_status
    operation.response_body = response_body


def execute_operation(
    db: Session,
    *,
    user_id: int,
    idempotency_key: str,
    operation_type: OperationType,
    amount: Decimal,
    source_account_id: int | None,
    destination_account_id: int | None,
    description: str | None,
) -> tuple[int, dict[str, Any]]:
    request_hash = _request_hash(
        operation_type,
        amount,
        source_account_id,
        destination_account_id,
        description,
    )

    try:
        user = db.scalar(
            select(User)
            .where(User.id == user_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        if user is None or not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required.",
            )

        existing = db.scalar(
            select(FinancialOperation).where(
                FinancialOperation.user_id == user_id,
                FinancialOperation.idempotency_key == idempotency_key,
            )
        )
        if existing is not None:
            result = _replay_or_conflict(existing, request_hash)
            db.commit()
            return result

        operation_timestamp = _operation_timestamp()
        day_start, next_day_start = _india_day_bounds(operation_timestamp)
        operation = FinancialOperation(
            user_id=user_id,
            idempotency_key=idempotency_key,
            request_hash=request_hash,
            operation_type=operation_type,
            status="processing",
            amount=amount,
            source_account_id=source_account_id,
            destination_account_id=destination_account_id,
            created_at=operation_timestamp,
        )
        db.add(operation)
        try:
            db.flush()
        except IntegrityError:
            db.rollback()
            existing = db.scalar(
                select(FinancialOperation).where(
                    FinancialOperation.user_id == user_id,
                    FinancialOperation.idempotency_key == idempotency_key,
                )
            )
            if existing is None:
                raise
            result = _replay_or_conflict(existing, request_hash)
            db.commit()
            return result

        if operation_type == "transfer" and source_account_id == destination_account_id:
            return _reject(
                db,
                operation,
                user_id,
                status.HTTP_409_CONFLICT,
                "Source and destination accounts must be different.",
            )

        account_ids = sorted(
            account_id
            for account_id in (source_account_id, destination_account_id)
            if account_id is not None
        )
        accounts = db.scalars(
            select(Account)
            .where(
                Account.id.in_(account_ids),
                Account.user_id == user_id,
            )
            .order_by(Account.id)
            .with_for_update()
        ).all()
        accounts_by_id = {account.id: account for account in accounts}

        if len(accounts_by_id) != len(set(account_ids)):
            return _reject(
                db,
                operation,
                user_id,
                status.HTTP_404_NOT_FOUND,
                "Account not found.",
            )

        source = accounts_by_id.get(source_account_id) if source_account_id else None
        destination = (
            accounts_by_id.get(destination_account_id)
            if destination_account_id
            else None
        )

        if any(not account.is_active for account in accounts):
            return _reject(
                db,
                operation,
                user_id,
                status.HTTP_409_CONFLICT,
                "Account is inactive.",
            )

        involved = [account for account in (source, destination) if account is not None]
        if any(account.currency != "INR" for account in involved):
            return _reject(
                db,
                operation,
                user_id,
                status.HTTP_409_CONFLICT,
                "Only INR accounts are supported.",
            )
        if (
            source is not None
            and destination is not None
            and source.currency != destination.currency
        ):
            return _reject(
                db,
                operation,
                user_id,
                status.HTTP_409_CONFLICT,
                "Accounts must use the same currency.",
            )

        if amount < Decimal("1.00") or amount > PER_OPERATION_LIMITS[operation_type]:
            return _reject(
                db,
                operation,
                user_id,
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "Amount is outside the permitted per-operation range.",
            )

        daily_total = db.scalar(
            select(func.coalesce(func.sum(FinancialOperation.amount), 0)).where(
                FinancialOperation.user_id == user_id,
                FinancialOperation.operation_type == operation_type,
                FinancialOperation.status == "completed",
                FinancialOperation.created_at >= day_start,
                FinancialOperation.created_at < next_day_start,
            )
        )
        if Decimal(str(daily_total)) + amount > DAILY_LIMITS[operation_type]:
            return _reject(
                db,
                operation,
                user_id,
                status.HTTP_409_CONFLICT,
                "Daily operation limit exceeded.",
            )

        if source is not None and source.balance < amount:
            return _reject(
                db,
                operation,
                user_id,
                status.HTTP_409_CONFLICT,
                "Insufficient funds.",
            )

        if destination is not None and destination.balance + amount > MAX_ACCOUNT_BALANCE:
            return _reject(
                db,
                operation,
                user_id,
                status.HTTP_409_CONFLICT,
                "Account balance limit exceeded.",
            )

        if operation_type == "deposit":
            if destination is None:
                raise RuntimeError("Deposit destination account invariant failed.")
            destination.balance += amount
            db.add(
                Transaction(
                    transaction_type="deposit",
                    amount=amount,
                    description=description,
                    status="completed",
                    account=destination,
                    operation=operation,
                )
            )
        elif operation_type == "withdrawal":
            if source is None:
                raise RuntimeError("Withdrawal source account invariant failed.")
            source.balance -= amount
            db.add(
                Transaction(
                    transaction_type="withdrawal",
                    amount=amount,
                    description=description,
                    status="completed",
                    account=source,
                    operation=operation,
                )
            )
        else:
            if source is None or destination is None:
                raise RuntimeError("Transfer account invariant failed.")
            source.balance -= amount
            destination.balance += amount
            db.add_all(
                [
                    Transaction(
                        transaction_type="transfer_out",
                        amount=amount,
                        description=description,
                        status="completed",
                        account=source,
                        operation=operation,
                    ),
                    Transaction(
                        transaction_type="transfer_in",
                        amount=amount,
                        description=description,
                        status="completed",
                        account=destination,
                        operation=operation,
                    ),
                ]
            )

        db.flush()
        transaction_ids = [transaction.id for transaction in operation.transactions]
        response_body: dict[str, Any] = {
            "operation_id": operation.id,
            "operation_type": operation_type,
            "status": "completed",
            "amount": format(amount, ".2f"),
            "currency": "INR",
            "source_account_id": source_account_id,
            "destination_account_id": destination_account_id,
            "source_balance": (
                format(source.balance, ".2f") if source is not None else None
            ),
            "destination_balance": (
                format(destination.balance, ".2f")
                if destination is not None
                else None
            ),
            "transaction_ids": transaction_ids,
        }
        _store_result(operation, status.HTTP_201_CREATED, response_body, "completed")
        db.add(
            _audit(
                user_id,
                f"{operation_type}.completed",
                operation,
            )
        )
        db.commit()
        return status.HTTP_201_CREATED, response_body
    except SQLAlchemyError:
        db.rollback()
        raise
    except HTTPException:
        db.rollback()
        raise
    except RuntimeError:
        db.rollback()
        raise


def _reject(
    db: Session,
    operation: FinancialOperation,
    user_id: int,
    response_status: int,
    detail: str,
) -> tuple[int, dict[str, Any]]:
    response_body = {"detail": detail}
    _store_result(operation, response_status, response_body, "rejected")
    db.add(
        _audit(
            user_id,
            f"{operation.operation_type}.rejected",
            operation,
        )
    )
    db.commit()
    return response_status, response_body


def raise_for_operation_result(
    response_status: int,
    response_body: dict[str, Any],
) -> None:
    if response_status >= 400:
        raise HTTPException(
            status_code=response_status,
            detail=response_body["detail"],
        )
