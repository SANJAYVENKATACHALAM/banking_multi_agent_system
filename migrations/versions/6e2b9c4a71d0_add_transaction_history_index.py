"""Add account transaction-history index.

Revision ID: 6e2b9c4a71d0
Revises: 3a7f9c2d1e6b
Create Date: 2026-11-26
"""
from typing import Sequence, Union

from alembic import op


revision: str = "6e2b9c4a71d0"
down_revision: Union[str, Sequence[str], None] = "3a7f9c2d1e6b"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_index(
        "ix_transactions_account_id_created_at_id",
        "transactions",
        ["account_id", "created_at", "id"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_transactions_account_id_created_at_id",
        table_name="transactions",
    )
