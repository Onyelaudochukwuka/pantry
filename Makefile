.PHONY: dev migrate seed test

dev: migrate frontend/node_modules
	@trap 'kill 0' INT TERM EXIT; \
	(cd backend && uv run uvicorn app:app --reload --port 8000) & \
	(cd frontend && npm run dev) & \
	wait

migrate: .env
	docker compose up -d --wait db
	cd backend && uv run alembic upgrade head

seed: migrate
	cd backend && uv run python -m scripts.seed_corpus

test: migrate
	cd backend && uv run pytest

.env:
	cp .env.example .env

frontend/node_modules: frontend/package.json frontend/package-lock.json
	cd frontend && npm ci
	touch $@
