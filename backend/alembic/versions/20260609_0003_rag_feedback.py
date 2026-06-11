from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op


revision: str = "20260609_0003"
down_revision: str | None = "20260608_0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    existing_tables = set(inspector.get_table_names())

    if "rag_feedback" not in existing_tables:
        op.create_table(
            "rag_feedback",
            sa.Column("id", sa.Integer(), nullable=False),
            sa.Column("user_id", sa.Integer(), nullable=False),
            sa.Column("answer_message_id", sa.Integer(), nullable=False),
            sa.Column("useful", sa.Boolean(), nullable=True),
            sa.Column("rating", sa.Integer(), nullable=True),
            sa.Column(
                "created_at",
                sa.DateTime(timezone=True),
                server_default=sa.text("now()"),
                nullable=False,
            ),
            sa.Column(
                "updated_at",
                sa.DateTime(timezone=True),
                server_default=sa.text("now()"),
                nullable=False,
            ),
            sa.ForeignKeyConstraint(["answer_message_id"], ["chat_messages.id"]),
            sa.ForeignKeyConstraint(["user_id"], ["users.id"]),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint(
                "user_id", "answer_message_id", name="uq_rag_feedback_user_answer"
            ),
        )
        op.create_index(op.f("ix_rag_feedback_id"), "rag_feedback", ["id"])
        op.create_index(
            op.f("ix_rag_feedback_user_id"), "rag_feedback", ["user_id"]
        )
        op.create_index(
            op.f("ix_rag_feedback_answer_message_id"),
            "rag_feedback",
            ["answer_message_id"],
        )


def downgrade() -> None:
    op.drop_index(op.f("ix_rag_feedback_answer_message_id"), table_name="rag_feedback")
    op.drop_index(op.f("ix_rag_feedback_user_id"), table_name="rag_feedback")
    op.drop_index(op.f("ix_rag_feedback_id"), table_name="rag_feedback")
    op.drop_table("rag_feedback")
