"""Add financial operations and transaction correlation.

Revision ID: 3a7f9c2d1e6b
Revises: 695ede143f23
Create Date: 2026-11-26
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "3a7f9c2d1e6b"
down_revision: Union[str, Sequence[str], None] = "695ede143f23"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "financial_operations",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("idempotency_key", sa.String(length=36), nullable=False),
        sa.Column("request_hash", sa.String(length=64), nullable=False),
        sa.Column("operation_type", sa.String(length=20), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("amount", sa.Numeric(precision=15, scale=2), nullable=False),
        sa.Column("source_account_id", sa.Integer(), nullable=True),
        sa.Column("destination_account_id", sa.Integer(), nullable=True),
        sa.Column("response_status", sa.Integer(), nullable=True),
        sa.Column("response_body", sa.JSON(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "user_id",
            "idempotency_key",
            name="uq_financial_operations_user_idempotency_key",
        ),
    )
    op.create_index(
        "ix_financial_operations_user_created_at",
        "financial_operations",
        ["user_id", "created_at"],
    )
    op.create_index(
        "ix_financial_operations_user_type_status_created",
        "financial_operations",
        ["user_id", "operation_type", "status", "created_at"],
    )
    op.add_column(
        "transactions",
        sa.Column("operation_id", sa.Integer(), nullable=True),
    )
    op.create_foreign_key(
        "fk_transactions_operation_id_financial_operations",
        "transactions",
        "financial_operations",
        ["operation_id"],
        ["id"],
    )
    op.create_index(
        "ix_transactions_operation_id",
        "transactions",
        ["operation_id"],
    )


def downgrade() -> None:
    op.drop_index("ix_transactions_operation_id", table_name="transactions")
    op.drop_constraint(
        "fk_transactions_operation_id_financial_operations",
        "transactions",
        type_="foreignkey",
    )
    op.drop_column("transactions", "operation_id")
    op.drop_index(
        "ix_financial_operations_user_type_status_created",
        table_name="financial_operations",
    )
    op.drop_index(
        "ix_financial_operations_user_created_at",
        table_name="financial_operations",
    )
    op.drop_table("financial_operations")
