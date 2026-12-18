CONFIG ?= baseline
CONCURRENCY ?= 4
export CONFIG
COMPOSE = docker compose
TEST_COMPOSE = docker compose -p nimbusdesk-contract -f docker-compose.test.yml

.PHONY: env validate up down clean health seed rebuild-memory test release-check eval load demo analyze

env:
	python -c "import shutil, pathlib; p = pathlib.Path('.env'); shutil.copy('.env.example', p) if not p.exists() else print('.env already exists')"

validate:
	python tools/validate_data.py

up:
	docker build -t nimbusdesk:local .
	$(COMPOSE) up -d --wait

down:
	$(COMPOSE) down

clean:
	$(COMPOSE) down -v
	$(TEST_COMPOSE) down -v

health:
	$(COMPOSE) exec -T agent uv run --no-sync python -m nimbus.client --url http://127.0.0.1:8000 health

seed:
	$(COMPOSE) exec -T agent uv run --no-sync python -m nimbus.seed

rebuild-memory:
	$(COMPOSE) exec -T agent uv run --no-sync python -m nimbus.seed --rebuild-memory

test:
	docker build -t nimbusdesk:local .
	$(TEST_COMPOSE) up --abort-on-container-exit --exit-code-from test-runner
	$(TEST_COMPOSE) down -v

release-check: validate test

eval:
	$(COMPOSE) exec -T -e CONFIG_PRESET=$(CONFIG) agent uv run --no-sync python -m nimbus.evaluate --preset $(CONFIG)

load:
	$(COMPOSE) exec -T -e CONFIG_PRESET=$(CONFIG) agent uv run --no-sync python -m nimbus.loadtest --preset $(CONFIG) --concurrency $(CONCURRENCY) --requests 10 --warmup 2

demo:
	$(COMPOSE) exec -T agent uv run --no-sync python -m nimbus.client --url http://127.0.0.1:8000 demo

analyze:
	$(COMPOSE) exec -T agent uv run --no-sync python -m nimbus.analyze
