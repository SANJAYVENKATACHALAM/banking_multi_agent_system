from datetime import datetime, timezone
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Path, Query, Response, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.auth import get_current_user, require_auth_configuration
from app.core.config import settings
from app.database.connection import get_db
from app.models.banking import Account, Transaction, User
from app.schemas.banking import (
    AccountResponse,
    MoneyOperationRequest,
    OperationResponse,
    TransactionPageResponse,
    TransactionResponse,
    TransferRequest,
)
from app.services.banking import (
    execute_operation,
    raise_for_operation_result,
)

router = APIRouter(
    prefix="/banking",
    tags=["banking"],
    dependencies=[Depends(require_auth_configuration)],
)


def _owned_account(db: Session, user_id: int, account_id: int) -> Account:
    account = db.scalar(
        select(Account).where(
            Account.id == account_id,
            Account.user_id == user_id,
        )
    )
    if account is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Account not found.",
        )
    return account


def _utc_naive(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Date filters must include a timezone.",
        )
    return value.astimezone(timezone.utc).replace(tzinfo=None)


def _idempotency_key(value: UUID) -> str:
    return str(value)


def _operation_response(
    body: dict[str, object],
    response: Response,
) -> OperationResponse:
    response.status_code = status.HTTP_201_CREATED
    return OperationResponse.model_validate(body)


@router.get("/accounts", response_model=list[AccountResponse])
def list_accounts(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[AccountResponse]:
    accounts = db.scalars(
        select(Account)
        .where(Account.user_id == current_user.id)
        .order_by(Account.id)
    ).all()
    return [AccountResponse.from_account(account) for account in accounts]


@router.get("/accounts/{account_id}", response_model=AccountResponse)
def get_account(
    account_id: Annotated[int, Path(gt=0, le=2147483647)],
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AccountResponse:
    return AccountResponse.from_account(
        _owned_account(db, current_user.id, account_id)
    )


@router.get("/accounts/{account_id}/balance")
def get_balance(
    account_id: Annotated[int, Path(gt=0, le=2147483647)],
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    account = _owned_account(db, current_user.id, account_id)
    return {
        "account_id": account.id,
        "balance": account.balance,
        "currency": account.currency,
    }


@router.get(
    "/accounts/{account_id}/transactions",
    response_model=TransactionPageResponse,
)
def list_transactions(
    account_id: Annotated[int, Path(gt=0, le=2147483647)],
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=100),
    transaction_type: str | None = Query(default=None, min_length=1, max_length=30),
    transaction_status: str | None = Query(
        default=None,
        alias="status",
        min_length=1,
        max_length=20,
    ),
    from_date: datetime | None = None,
    to_date: datetime | None = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> TransactionPageResponse:
    _owned_account(db, current_user.id, account_id)
    start = _utc_naive(from_date)
    end = _utc_naive(to_date)
    if start is not None and end is not None and start >= end:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="from_date must be earlier than to_date.",
        )

    filters = [Transaction.account_id == account_id]
    if transaction_type:
        filters.append(Transaction.transaction_type == transaction_type)
    if transaction_status:
        filters.append(Transaction.status == transaction_status)
    if start is not None:
        filters.append(Transaction.created_at >= start)
    if end is not None:
        filters.append(Transaction.created_at < end)

    total = db.scalar(
        select(func.count()).select_from(Transaction).where(*filters)
    ) or 0
    transactions = db.scalars(
        select(Transaction)
        .where(*filters)
        .order_by(Transaction.created_at.desc(), Transaction.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()
    items = [
        TransactionResponse(
            id=transaction.id,
            transaction_type=transaction.transaction_type,
            amount=transaction.amount,
            description=transaction.description,
            status=transaction.status,
            created_at=(
                transaction.created_at.replace(tzinfo=timezone.utc)
                if transaction.created_at.tzinfo is None
                else transaction.created_at
            ),
        )
        for transaction in transactions
    ]
    return TransactionPageResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
    )


@router.post(
    "/accounts/{account_id}/deposits",
    response_model=OperationResponse,
    status_code=status.HTTP_201_CREATED,
)
def deposit(
    account_id: Annotated[int, Path(gt=0, le=2147483647)],
    payload: MoneyOperationRequest,
    response: Response,
    idempotency_key: UUID = Header(alias="Idempotency-Key"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> OperationResponse:
    if (
        settings.app_env.casefold() not in {"development", "test"}
        or not settings.allow_sandbox_deposits
    ):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Deposits require a verified funding source.",
        )
    result_status, body = execute_operation(
        db,
        user_id=current_user.id,
        idempotency_key=_idempotency_key(idempotency_key),
        operation_type="deposit",
        amount=payload.amount,
        source_account_id=None,
        destination_account_id=account_id,
        description=payload.description,
    )
    raise_for_operation_result(result_status, body)
    return _operation_response(body, response)


@router.post(
    "/accounts/{account_id}/withdrawals",
    response_model=OperationResponse,
    status_code=status.HTTP_201_CREATED,
)
def withdraw(
    account_id: Annotated[int, Path(gt=0, le=2147483647)],
    payload: MoneyOperationRequest,
    response: Response,
    idempotency_key: UUID = Header(alias="Idempotency-Key"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> OperationResponse:
    result_status, body = execute_operation(
        db,
        user_id=current_user.id,
        idempotency_key=_idempotency_key(idempotency_key),
        operation_type="withdrawal",
        amount=payload.amount,
        source_account_id=account_id,
        destination_account_id=None,
        description=payload.description,
    )
    raise_for_operation_result(result_status, body)
    return _operation_response(body, response)


@router.post(
    "/transfers",
    response_model=OperationResponse,
    status_code=status.HTTP_201_CREATED,
)
def transfer(
    payload: TransferRequest,
    response: Response,
    idempotency_key: UUID = Header(alias="Idempotency-Key"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> OperationResponse:
    result_status, body = execute_operation(
        db,
        user_id=current_user.id,
        idempotency_key=_idempotency_key(idempotency_key),
        operation_type="transfer",
        amount=payload.amount,
        source_account_id=payload.source_account_id,
        destination_account_id=payload.destination_account_id,
        description=payload.description,
    )
    raise_for_operation_result(result_status, body)
    return _operation_response(body, response)
