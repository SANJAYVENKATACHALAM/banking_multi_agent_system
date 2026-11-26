from datetime import datetime
from decimal import Decimal, InvalidOperation
import re

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.banking import Account


class AccountResponse(BaseModel):
    id: int
    account_number: str
    account_type: str
    balance: Decimal
    currency: str
    is_active: bool

    @classmethod
    def from_account(cls, account: Account) -> "AccountResponse":
        number = account.account_number
        return cls(
            id=account.id,
            account_number=f"****{number[-4:]}",
            account_type=account.account_type,
            balance=account.balance,
            currency=account.currency,
            is_active=account.is_active,
        )


class TransactionResponse(BaseModel):
    id: int
    transaction_type: str
    amount: Decimal
    description: str | None
    status: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class TransactionPageResponse(BaseModel):
    items: list[TransactionResponse]
    total: int
    page: int
    page_size: int


class MoneyOperationRequest(BaseModel):
    amount: Decimal = Field(gt=0)
    description: str | None = Field(default=None, max_length=500)

    @field_validator("amount", mode="before")
    @classmethod
    def parse_decimal_string(cls, value: object) -> Decimal:
        if not isinstance(value, str):
            raise ValueError("Amount must be supplied as a decimal string.")
        if len(value) > 16:
            raise ValueError("Amount exceeds the supported precision.")
        if re.fullmatch(r"[0-9]+(?:\.[0-9]{1,2})?", value) is None:
            raise ValueError("Amount must be a plain decimal with at most two places.")
        try:
            amount = Decimal(value)
        except InvalidOperation as error:
            raise ValueError("Amount must be a valid decimal string.") from error
        if not amount.is_finite():
            raise ValueError("Amount must have at most two decimal places.")
        return amount

    @field_validator("description")
    @classmethod
    def normalize_description(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None


class TransferRequest(MoneyOperationRequest):
    source_account_id: int = Field(gt=0, le=2147483647)
    destination_account_id: int = Field(gt=0, le=2147483647)


class OperationResponse(BaseModel):
    operation_id: int
    operation_type: str
    status: str
    amount: Decimal
    currency: str
    source_account_id: int | None
    destination_account_id: int | None
    source_balance: Decimal | None
    destination_balance: Decimal | None
    transaction_ids: list[int]
