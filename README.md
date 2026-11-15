# Beliberda / Robast — H123 + Qwen

Сайт для создания черновиков объявлений об услугах: **HTML/JS → FastAPI → H123_robust → Qwen3.5-9B-Q8_0**.
Есть автоматическое определение услуг, загрузка JSON/CSV/TXT, потоковый прогресс,
редактирование карточек, копирование и экспорт JSON/CSV. Объявления не публикуются автоматически.

## Запуск из GitHub — без отдельного архива

Требования: Linux x86_64, Python **3.12** с venv, Node **22+**, make, Docker
с NVIDIA Container Toolkit. Проверено на RTX 5090 32 ГБ и драйвере 595.99.02.
Lock-файл содержит PyTorch с CUDA 13.2: нужен совместимый драйвер.
Для Qwen, энкодера и KV-кэша рекомендуется GPU с 24+ ГБ VRAM.
Нужно около **35 ГБ свободного диска** для весов, временной сборки, Python и Docker,
плюс место под сам репозиторий и системные кэши. Первый запуск требует интернета.

```bash
git clone https://github.com/ssoberin/beliberda.git
cd beliberda
make install
make models
make up
```

**Сайт: http://127.0.0.1:15181** — это форма приложения, не Swagger.
Backend: http://127.0.0.1:18009, документация API: `/docs`.

`make models` автоматически скачивает **точные проверенные веса из Releases этого
же GitHub-репозитория**, сверяет размеры и SHA-256, собирает части GGUF. Никакого
`h123-demo*.tar.zst`, ручного поиска моделей или Hugging Face-токена не требуется.
Небольшие веса H123 и их manifest находятся непосредственно в Git.
Большие файлы (~10.7 ГБ) размещены в [model-assets-v1](https://github.com/ssoberin/beliberda/releases/tag/model-assets-v1),
поскольку GitHub ограничивает размеры Git-файлов и отдельных release assets.
После загрузки генератор и энкодер работают локально.
Python-пакеты устанавливаются из PyPI, Docker-образы — из GHCR/Docker Hub.
Это не полностью автономная установка без интернета.

Если `node` не в PATH, передавайте `NODE=/полный/путь/node` командам `up` и `test`.
Если порты или имена уже заняты, переопределите их вместе:

```bash
make up SITE_PORT=5173 BACKEND_PORT=18019 \
  SITE_UNIT=beliberda-site BACKEND_UNIT=beliberda-backend \
  LLAMA_CONTAINER=beliberda-llama PROXY_CONTAINER=beliberda-proxy
```

Qwen использует локальные порты 8002 (llama.cpp) и 8000 (мост API).
Чтобы использовать **уже запущенную такую же Qwen3.5** на этих портах,
добавьте `QWEN_MODE=existing`. При остановке передавайте те же переопределения.
`make up` использует пользовательский systemd для backend/сайта; нужна активная
пользовательская systemd-сессия. Постоянный автозапуск этих двух процессов не включается.
Контейнеры Qwen создаются с `restart=unless-stopped`; `make down` их останавливает.

## Проверка и остановка

```bash
make verify       # SHA-256 больших весов, H123 и исходников признаков
make check        # готовность модели, классификатора и сайта
make smoke        # два синтетических объявления через настоящий API
make test         # backend, загрузчик моделей, frontend и CSV CLI
make logs
make down
```

```bash
make csv INPUT=/path/to/input.csv OUTPUT=/path/to/new-output.csv
```

В CSV нужен `description`; `testcase`, `mcId`, `title` необязательны. Результат:
`testcase,microcats,descriptions`, где последние поля — JSON-массивы.
Подробности: [backend](backend/README.md), [frontend](frontend/README.md),
[происхождение весов](deploy/MODELS.md).

## Структура

- `backend/` — актуальный FastAPI: классификация, генерация, файлы, NDJSON.
- `frontend/` — рабочий интерфейс и Node-прокси; npm-зависимости не нужны.
- `models/h123/` — фиксированные CatBoost, SGD, retrieval-векторы и manifest.
- `scripts/download_models.py`, `deploy/model-assets.json` — загрузка и SHA-256.
- `deploy/qwen_proxy.py` — мост llama.cpp для структурированных ответов.
- `avito_compare/`, `datasets/`, `output/` — сохранённые эксперименты и отчёты.
- `ml-service/` — исторический API, **для этого сайта не запускается**.

Ветки объединены в `main`, история разработки сохранена. Старые инструкции
в `deploy/HISTORICAL_README.md`, `INTEGRATION.md` и `PIPELINE_RUN.md` описывают
предыдущие этапы; для нового запуска используйте команды выше.

## Ограничения

По умолчанию сервисы слушают только localhost: входящей авторизации нет.
Не открывайте их в Интернет без авторизации и сетевой защиты. Qwen может
ошибаться: тексты и условия нужно проверить перед публикацией.
Пороги H123 — 0.5, дополнительные классы — 102–106; исходная категория исключается.
Секреты, `.env`, окружения и локальный архив не включаются в Git.
