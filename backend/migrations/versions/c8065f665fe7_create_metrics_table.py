"""create metrics table

Revision ID: c8065f665fe7
Revises: 
Create Date: 2026-05-28 13:53:46.175428

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'c8065f665fe7'
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE IF NOT EXISTS metrics (
            id SERIAL PRIMARY KEY,
            "date" DATE NOT NULL,
            product TEXT NOT NULL,
            metric TEXT NOT NULL,
            value REAL NOT NULL,
            UNIQUE(date, product, metric)
        )
    """)


def downgrade() -> None:
    op.execute("""
        DROP TABLE IF EXISTS metrics;
    """)
