# ДЗ 3

## Основные файлы 
 - Отчёт [reports/REPORT.md](reports/REPORT.md)
- Две разобранные трассы [trace_rag_citation.json](reports/traces/trace_rag_citation.json) и [trace_lost_write_recovery.json](reports/traces/trace_lost_write_recovery.json)
- Исходные замеры оценки и нагрузки `results/eval_*_latest.jsonl` и `results/load_*_latest.jsonl`

## Инструкция запуска

Нужен Docker Desktop / Docker Engine с Compose v2 и GNU Make (или прямые команды `docker compose`). Наличие Python для `tools/validate_data.py`. Все тесты и оценка запускаются внутри контейнера.

### 1. Проверка фикстур и тесты оффлайн без апи ключа

```bash
make validate
make test
```

### 2. Запуск стенда с внешним ллм апи

```bash
make env
# Нужно вписать LLM_API_KEY (и LLM_BASE_URL / LLM_MODEL) в .env
make up CONFIG=baseline
make health
make seed
```
- Web UI доступен на `http://127.0.0.1:8000/`.

### 3. Демонстрация, оценка и нагрузка

```bash
make demo                                    # CLI демо 5 сценариев
make eval CONFIG=baseline                    # прогон 12 сценариев из cases_eval.jsonl
make eval CONFIG=candidate                   # прогон candidate (rerank_lexical_weight=0.35)
make load CONFIG=baseline CONCURRENCY=1      # прогрев + 10 запросов
make load CONFIG=baseline CONCURRENCY=4
make load CONFIG=baseline CONCURRENCY=8
make analyze                                 # сводка в DuckDB
```

## Какие еще команды есть

- `make rebuild-memory` Удалить устаревшие векторы и достроить недостающие из `memory_facts` 
- `make down` Остановить контейнеры с сохранением томов PostgreSQL и кэша модели 
- `make clean` Остановить контейнеры и удалить тома основного и тестового стеков 
- `make release-check` Проверить данные validate_data.py и прогнать все офлайн-тесты `make test`


## Какие сделал выборы по стеку

- `nimbus/api/agent.py` (порт `8000`) FastAPI, Bearer-аутентификация, SSE-стриминг `POST /v1/chat/stream`, управление памятью `/v1/memory`, подтверждение `/v1/proposals/{id}/confirm`, трассы `/v1/requests/{id}/trace`, Prometheus `/metrics` и WebUI.
- `nimbus/api/domain.py` (порт `8001`) внешний http сервис поверх `data/service_state.json`: учётные записи, статусы сервисов, обращения с RBAC проверкой, `Idempotency-Key` .
- **БД:**`PostgreSQL 16 + pgvector` хранилище с таблицами схемами (`domain.*`, `knowledge_generations`, `knowledge_chunks`, `dialogs`, `messages`, `agent_requests`, `request_traces`, `memory_facts`, `memory_index`, `proposals`).
- **Эмбеддинги:** локальный ONNX `fastembed` (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, 384 dim).
- **Конфигурация:** Hydra ([conf/config.yaml](conf/config.yaml), пресеты [baseline.yaml](conf/preset/baseline.yaml) и [candidate.yaml](conf/preset/candidate.yaml)).
- **Аналитика:** DuckDB ([nimbus/analyze.py](nimbus/analyze.py)) для расчёта медиан и таблиц по логам.
