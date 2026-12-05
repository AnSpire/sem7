# mentor — ИИ-наставник (этап 1: пилотный RAG)

Наставник отвечает студенту строго по загруженным материалам курса со ссылками `[n]` на фрагменты.
Если ответа в материалах нет, он отвечает «В материалах курса этого нет.»

Конвейер: PDF → блоки (страница, раздел) → чанки → эмбеддинги `bge-m3` → файловый индекс (numpy) →
поиск top-k → ответ локальной LLM через Ollama → разбор ссылок. Логика сервисов зависит только от
интерфейсов в `mentor/ports.py`; CLI и API используют общую сборку адаптеров в `mentor/runtime.py`.

## Установка

### Docker Compose

Из корня проекта выполните:

```bash
docker compose build mentor
docker compose up -d --wait ollama
docker compose exec ollama ollama pull bge-m3
docker compose exec ollama ollama pull qwen3:8b
docker compose run --rm mentor doctor
```

Добавьте PDF по путям из `config.yaml` или укажите свои файлы внутри папки проекта. Затем постройте индекс и задайте вопрос:

```bash
docker compose run --rm mentor ingest
docker compose run --rm mentor ask "Что такое множество?"
```

Compose монтирует корень проекта в `/app`. Изменения Python-кода, `config.yaml` и PDF видны при следующем вызове CLI. После изменения PDF пересоберите индекс командой `ingest`. Индекс и отчёты сохраняются на хосте в `data/` и `runs/`. Зависимости установлены в образе отдельно от `/app`. После обновления `uv.lock` повторите `docker compose build mentor`.

Ollama по умолчанию работает на CPU. Скачанные модели сохраняются в томе `ollama-models`.

### Локальная установка

1. Установите [uv](https://docs.astral.sh/uv/getting-started/installation/):
   - macOS / Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
   - Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
2. Разверните проект: `uv sync` (Python 3.12 скачается сам, зависимости — из `uv.lock`).
3. Установите [Ollama](https://ollama.com/download) нативно (не в Docker: на Mac Docker не даёт доступа
   к GPU Apple Silicon). macOS: `brew install ollama && brew services start ollama`.
4. Скачайте модели:
   ```bash
   ollama pull bge-m3      # эмбеддинги
   ollama pull qwen3:8b    # LLM (Mac M4 / RTX 2060)
   ollama pull qwen3:4b    # вторая LLM; на Mac с 24 ГБ+ можно qwen3:30b-a3b
   ```
5. Проверьте: `uv run mentor doctor` (или `uv run mentor doctor --model qwen3:4b`).

Зависимости добавляются только через `uv add` (`uv add --dev` для инструментов). `pip`, `venv`,
`requirements.txt` не используются.

### macOS + iCloud «Документы»

Если проект лежит в синхронизируемой с iCloud папке, iCloud ставит флаг `hidden` на файлы `.venv`,
а Python 3.12 игнорирует скрытые `.pth` — `uv run mentor` падает с `No module named 'mentor'`.
Решение — держать окружение в папке `.nosync`, которую iCloud не трогает:

```bash
rm -rf .venv .venv.nosync && mkdir .venv.nosync && ln -s .venv.nosync .venv && uv sync
```

## Команды

```bash
uv run mentor ingest                 # парсинг → нарезка → эмбеддинги → data/index/
uv run mentor ingest --parse-only    # только парсинг и нарезка (data/parsed/*.md для проверки)
uv run mentor search "метод __init__"           # поиск без LLM (top-3)
uv run mentor ask "Что такое множество?"        # ответ со ссылками и найденными фрагментами
uv run mentor ask "Что такое множество?" --model qwen3:4b --top-k 8
uv run mentor ask "Кто создал Python?" --no-rag # голая модель без материалов
uv run mentor eval --model qwen3:8b --tag mac-m4             # 22 контрольных вопроса
uv run mentor eval --model qwen3:8b --no-rag --tag mac-m4
uv run mentor eval --only 1,5,M1 --top-k 8
uv run mentor report runs/*          # results.csv, results.md в каждом прогоне + runs/comparison.md
```

Любой параметр из `config.yaml` можно переопределить: `--model`, `--top-k`, `--min-score`,
`--config путь/к/config.yaml`.

Проверки качества кода: `uv run pytest`, `uv run ruff check .`, `uv run ruff format .`.

## REST API

Запустите из корня проекта `uv run uvicorn mentor.api:app`. Swagger UI доступен по адресу
<http://127.0.0.1:8000/docs>.

| Метод | Путь | Результат |
| --- | --- | --- |
| `GET` | `/api/v1/knowledge-base` | Список баз в формате `[ {"id": "progit-v1", "folder": "progit"} ]`. |
| `POST` | `/api/v1/knowledge-base` | Принимает `{"id": "progit-v1"}` и возвращает выбранную базу в формате `{"id": "progit-v1", "folder": "progit"}`. Для неизвестного ID возвращает `404`. |
| `POST` | `/api/v1/answers` | Принимает `{"question": "Что такое коммит?"}`. Возвращает `answer_text`, `refused` и `citations`. Если в материалах нет ответа, возвращает `200` с `refused: true`. |
| `POST` | `/api/v1/search` | Принимает `{"query": "коммит", "top_k": 3}`. Возвращает фрагменты с документами, страницами и оценками сходства. Если `top_k` пропустить, используется конфиг базы. |
| `GET` | `/api/v1/knowledge-base/documents/{doc_id}/pdf` | Открывает PDF из выбранной базы. Для перехода к странице из `citations[].page_from` добавьте `#page=N` к URL. Неизвестный документ или отсутствующий файл даёт `404`. |
| `GET` | `/health/ready` | Возвращает `200` с `status: ready` и `kb_id`, если индекс доступен, соответствует конфигу и нужные модели есть в Ollama. Иначе возвращает `503`. |

При запуске API читает `config.yaml` и `config.*.yaml` в корне проекта. Идентификаторы `kb_id`
должны быть уникальными. Поле `folder` содержит имя ближайшей общей папки с PDF базы. До первого
выбора используется база из `config.yaml`, а при его отсутствии — первая база из списка. Выбор
общий для клиентов одного процесса API и сбрасывается при перезапуске.

Пустой вопрос или запрос поиска даёт `422`. Ответы и поиск требуют готового индекса выбранной базы.
При недоступности индекса или нужной модели API возвращает `503`. Чтобы собрать индекс Pro Git,
выполните `uv run mentor ingest --config config.progit.yaml`.

## Результаты прогонов

`runs/<YYYYMMDD-HHMM>_<model>_<mode>_<tag>/`:

- `config.json` — эффективный конфиг, манифест индекса, git sha, хост, версия Ollama;
- `records.jsonl` — по строке на вопрос: ответ, ссылки, найденные фрагменты с полным текстом и
  метаданными, `top_score`, время, автоматические проверки, предварительные коды ошибок
  (R1, R2, S1, S2, G2?) и пустые поля для ручной оценки;
- `results.csv` — таблица по шаблону методики (`;`, UTF-8 с BOM, открывается в Excel); колонки
  «Оценка» и «Комментарий / тип ошибки» заполняются вручную по таблицам 5–7 методики;
- `results.md` — сводка и разбор каждого вопроса.

Автоматические проверки — подсказки, а не оценка. Совпадение раздела: раздел чанка равен эталонному
или вложен в него в любую сторону (`9.3.1` ~ `9.3`, эталон `9` покрывает любой `9.x`).

## Как добавить документы в базу знаний

1. Положите PDF в проект.
2. В `config.yaml` задайте новый `knowledge_base.kb_id` и перечислите файлы явно (glob не
   используется):
   ```yaml
   knowledge_base:
     kb_id: course-v1
     documents:
       - {doc_id: L1, title: "Лекция 1. Введение", path: "materials/lecture1.pdf", chapter: 1}
   ```
   `chapter` — номер главы: заголовок раздела распознаётся как строка вида `1.2.3 Заголовок`, первое
   число которой равно `chapter`, набранная крупнее основного текста.
3. Выполните `uv run mentor ingest --parse-only`, проверьте разделы и страницы в `data/parsed/*.md`,
   затем `uv run mentor ingest`.

Если параметры нарезки, модель эмбеддингов или сами PDF изменились, индекс нужно пересобрать — при
расхождении с `data/index/manifest.json` команды `ask`/`eval` об этом сообщат.

⚠️ `Otsenka_raboty_sistemy.pdf` (методика с эталонными ответами) и `mentor/eval/questions.yaml`
нельзя добавлять в базу знаний: `ingest` откажется работать, а `tests/test_index_isolation.py`
проверяет, что их нет в индексе.
