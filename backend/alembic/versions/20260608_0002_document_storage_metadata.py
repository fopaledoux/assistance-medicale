from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op


revision: str = "20260608_0002"
down_revision: str | None = "20260608_0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    existing_columns = {
        column["name"] for column in inspector.get_columns("documents")
    }
    existing_indexes = {
        index["name"] for index in inspector.get_indexes("documents")
    }
    existing_constraints = {
        constraint["name"] for constraint in inspector.get_unique_constraints("documents")
    }

    if "storage_backend" not in existing_columns:
        op.add_column(
            "documents",
            sa.Column(
                "storage_backend",
                sa.String(length=50),
                server_default="local",
                nullable=False,
            ),
        )
        op.alter_column("documents", "storage_backend", server_default=None)

    if "file_hash" not in existing_columns:
        op.add_column(
            "documents",
            sa.Column("file_hash", sa.String(length=64), nullable=True),
        )

    if "file_size" not in existing_columns:
        op.add_column(
            "documents",
            sa.Column("file_size", sa.Integer(), server_default="0", nullable=False),
        )
        op.alter_column("documents", "file_size", server_default=None)

    if "ix_documents_file_hash" not in existing_indexes:
        op.create_index(
            op.f("ix_documents_file_hash"),
            "documents",
            ["file_hash"],
            unique=False,
        )

    if "uq_documents_owner_hash" not in existing_constraints:
        op.create_unique_constraint(
            "uq_documents_owner_hash",
            "documents",
            ["owner_id", "file_hash"],
        )


def downgrade() -> None:
    op.drop_constraint("uq_documents_owner_hash", "documents", type_="unique")
    op.drop_index(op.f("ix_documents_file_hash"), table_name="documents")
    op.drop_column("documents", "file_size")
    op.drop_column("documents", "file_hash")
    op.drop_column("documents", "storage_backend")
