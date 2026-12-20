# Предсказание цены жилья: ML Pipeline и Docker

Задача регрессии: предсказать `price` по местоположению и характеристикам жилья.
Данные: S3-бакет `mlops26-course-bucket`, объект `prepared/listings.csv`.
Доступ предоставляется ключами курса; секреты не хранятся в Git.

## Структура

- `notebooks/01_training.ipynb`: исследование, базовая модель и метрики.
- `notebooks/02_pipeline.ipynb`: единый Pipeline и сериализация.
- `src/train.py`: чтение S3, очистка, обучение, оценка и сохранение.
- `src/api.py`: FastAPI, загрузка готового Pipeline и POST /predict.
- `Dockerfile.train`, `Dockerfile.api`: отдельные образы.
- `compose.yaml`: train, api и общий volume model_data.
- `requirements.txt`: общие версии зависимостей для двух образов.
- `examples/predict.json`: пример запроса.

## Подготовка

Требуется установленный и запущенный Docker с Compose v2.
Из корня репозитория:

```bash
cp .env.example .env
```

Заполните `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY` в `.env`.
Остальные параметры: `AWS_DEFAULT_REGION=ru-central1`,
`S3_ENDPOINT_URL=https://storage.yandexcloud.net`,
`S3_BUCKET=mlops26-course-bucket`, `S3_KEY=prepared/listings.csv`.
Если .env уже настроен, не заменяйте его шаблоном.

`.env` должен игнорироваться Git; `.env.example` содержит только шаблон.
`.dockerignore` исключает секреты и остальные ненужные файлы из сборки.
API получает только MODEL_PATH; ключи S3 передаются исключительно train.

## Полный запуск

```bash
docker compose up --build
```

Сначала train читает CSV из S3, удаляет полные дубликаты и разделяет объявления
по listing_id. Числовые пропуски заполняются медианами train, категории кодируются
OneHotEncoder. Предобработка и RandomForest обучаются в едином Pipeline.
В логах выводятся MAE, RMSE и R2 на test. Затем Pipeline сохраняется в
`/models/model.pkl`, проверяется загрузка и совпадение предсказаний; train выходит
с кодом 0. Это нормальное завершение batch-задачи.

После успешного завершения train стартует api благодаря
`depends_on: condition: service_completed_successfully`. API загружает модель
один раз при старте и не обучает её. Общий volume model_data подключён к API
только для чтения. Если файл отсутствует или повреждён, API не запускается.

Для полного запуска не используйте --abort-on-container-exit из этапа Batch:
завершение train не должно останавливать работающий API.

## Проверка HTTP

В другом терминале, из корня проекта:

```bash
curl --fail http://localhost:8000/health
curl --fail-with-body -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  --data-binary @examples/predict.json
```

Health возвращает `{"status":"ok"}`. Ответ predict имеет вид
`{"prediction":123.45}` (число приведено только как пример, фактическое зависит
от обученной модели).

Документация и интерактивная отправка запросов: http://localhost:8000/docs.

Запрос содержит один JSON-объект с координатами, accommodates, характеристиками
жилья и тремя категориальными признаками. bathrooms, bedrooms, beds и
minimum_nights допускают null или отсутствие: пропуски заполняет Pipeline.
Остальные поля обязательны. listing_id, snapshot_date и price передавать не нужно.
Неизвестные категории допускаются; некорректный JSON/поля возвращают HTTP 422.

## Остановка и хранение модели

Ctrl+C останавливает запуск на переднем плане. Очистка контейнеров:

```bash
docker compose down
```

Модель остаётся в именованном volume. `docker compose down -v` удалит volume
вместе с моделью. При следующем полном запуске обучение выполняется снова.
Для проверки одного train можно использовать:

```bash
docker compose up --build --no-deps --exit-code-from train train
```

## Ноутбуки

Оба ноутбука запускаются последовательно в Colab. Добавьте секреты
AWS_ACCESS_KEY_ID и AWS_SECRET_ACCESS_KEY и разрешите доступ к ним.
Второй ноутбук также поддерживает переменные окружения при локальном запуске.
Артефакт из Colab не нужно вручную переносить в Docker: train создаёт его сам.

## Git и сдача

Каждый этап выполняется в отдельной ветке с Pull Request в main.
Для сдачи используется ссылка на репозиторий; в main должны находиться
ноутбуки, скрипты, Dockerfile, Compose и инструкции. model.pkl в Git не требуется.

## Выполненная проверка

Проверен полный запуск обоих контейнеров на данных курса: train успешно
сохранил Pipeline, затем API загрузил его из volume. Метрики: MAE 107.825224,
RMSE 396.350622, R2 0.109170. POST /predict с examples/predict.json вернул
HTTP 200 и {"prediction":239.96869419372308}.

Дополнительно проверены API через TestClient: пропущенные числовые поля,
неизвестные категории, отклонение некорректных запросов, отсутствие обучения
при запуске API и отказ старта при отсутствии модели.

## MLflow

Ноутбук `notebooks/03_mlflow.ipynb` запускает две конфигурации RandomForest
на одном и том же разбиении по `listing_id`. В MLflow сохраняются гиперпараметры,
метрики на тестовой выборке и обученный Pipeline. Tracking store локальный,
отдельный сервер и UI не нужны. В Colab перед запуском добавьте
`AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY` в Secrets. Результаты экспериментов
хранятся в `.mlflow/` и не попадают в Git.

## Тесты

Установите инструменты разработки и запустите весь набор локально:

```bash
python -m pip install -r requirements-dev.txt
pytest
```

Тесты используют небольшие искусственные данные и mock S3; реальные ключи,
полное обучение, Docker и работающий API-сервис не нужны.

## Continuous integration

GitHub Actions runs `pytest` on every push and pull request. The workflow uses
Python 3.12 and `requirements-dev.txt`; it does not need Docker, S3 credentials,
MLflow server or a full model-training run.

## Streamlit-анализ предсказаний

Установите инструменты разработки, если ещё не сделали этого, и запустите
локальный интерфейс:

```bash
python -m pip install -r requirements-dev.txt
streamlit run app.py
```

Загрузите CSV базовой и новой выборок. В каждом файле нужна числовая колонка
`prediction`; метки и доступ к API не требуются. Приложение показывает число
валидных предсказаний, описательные статистики, наложенные гистограммы и
ящики с усами для сравнения распределений.
