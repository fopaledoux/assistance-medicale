.PHONY: dev test logs down migrate ingest index llm-test

dev:
	docker compose up --build

test:
	docker compose run --rm backend python -m pytest

logs:
	docker compose logs -f

down:
	docker compose down

migrate:
	docker compose run --rm backend alembic upgrade head

ingest:
	docker compose run --rm backend python -m app.ingestion.pipeline

index:
	docker compose run --rm backend python -m app.rag.vectorstore index

llm-test:
	docker compose run --rm backend python -m app.rag.llm "Reponds en une phrase: bonjour."
