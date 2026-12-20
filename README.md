# Collection Scoring

Путь В, классический ML. Сотрудник взыскания банка использует вероятность выхода клиента из просрочки в следующем месяце для сегментации портфеля и расстановки приоритетов.

## Архитектура

Airflow (LocalExecutor и PostgreSQL) запускает обработку CSV, обучение и оценку. MLflow хранит эксперименты в SQLite, модели в постоянном томе. FastAPI при старте загружает из Registry модель по алиасу и порог из связанного run.

## Данные и модели

[UCI, Yeh, 2009](https://doi.org/10.24432/C55S3H), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Готовый CSV содержит 4438 клиентов с PAY_2 ≥ 1. Из данных апреля–августа 2005 года рассчитаны 12 признаков лимита, просрочки, счетов и платежей. Цель — PAY_0 ≤ 0 в сентябре. Команда `python data/prepare_dataset.py` скачивает XLS и сверяет копию в state с CSV. При обучении сеть для данных не нужна.

StandardScaler и LogisticRegression сравниваются с CatBoost на CPU. Разбиение 70/15/15 со стратификацией, seed 42. Для каждой модели порог максимизирует F1 на validation. Выпуск требует validation ROC-AUC ≥ 0,85. По умолчанию выбирается лучшая модель по этой метрике. Test используется после выбора.

## Установка и запуск

Linux или WSL2, Python 3.12 с venv, Git, OpenSSL, Docker Compose v2+, желательно 16 ГБ памяти. Если в Ubuntu отсутствует ensurepip, создайте окружение через `python3 -m venv --without-pip .venv` и установите pip внутри него через `.venv/bin/python` с [get-pip.py](https://bootstrap.pypa.io/get-pip.py). Стандартный запуск после получения доступа

```bash
git clone https://github.com/VadimKornilin/collection-scoring.git
cd collection-scoring
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash setup.sh
docker compose build mlflow airflow-scheduler
docker compose up -d --no-build
docker compose ps
```

| Интерфейс | Доступ |
|---|---|
| [Airflow](http://localhost:8080) | admin, пароль локально через `grep '^ADMIN_PASSWORD=' .env` |
| [MLflow](http://localhost:5000) | Эксперимент collection_scoring |
| [Swagger](http://localhost:8000/docs) | Интерактивный запрос |

## Обучение и оценка

Дождитесь появления DAG collection_scoring. Для демонстрации сначала выпустите baseline, затем проверьте блокировку и запустите обычный выбор. Выполняйте команды по очереди, ожидая завершения DAG в Airflow.

```bash
docker compose exec airflow-scheduler airflow dags trigger collection_scoring -c '{"baseline":true}'
# После success
bash switch.sh champion
docker compose exec airflow-scheduler airflow dags trigger collection_scoring -c '{"dummy":true}'
# Ожидается failed на validate
docker compose exec airflow-scheduler airflow dags trigger collection_scoring
# После success
bash switch.sh champion
```

Для отдельного запуска без Airflow и без переменной MLFLOW_TRACKING_URI выполните `python -m pipeline.run`. Отчёт появится в state, локальный Registry в mlruns. Команда `python -m pipeline.run --dummy` должна вернуть ненулевой код. Оценка включает [15 случаев](eval/v1.jsonl). При замене CSV пересоздайте их через `python -m pipeline.make_eval` и зафиксируйте изменения в Git.

## API

| Метод | Назначение |
|---|---|
| GET /health | Готовность, 503 до загрузки |
| GET /version | Номер активной версии |
| POST /predict | Прогноз для одного клиента |

```bash
curl -sS localhost:8000/predict -H 'Content-Type: application/json' -d '{"credit_limit":50000,"current_delinquency":2,"max_delinquency":2,"months_in_delinquency":4,"current_bill_amount":51631,"mean_bill_amount":48510.2,"bill_amount_change":751,"last_payment_amount":5160,"mean_payment_amount":2684.2,"months_without_payment":1,"credit_utilization":1.03262,"payment_to_credit_limit":0.1032}'
```

Пример ответа

```json
{"request_id": "cbd9024419554770ae49621f0144d7e1", "probability": 0.0055894515988908645, "prediction": 0, "model_version": "2"}
```

## Тестирование и CI

`python -m pytest -q` проверяет API, качество, данные и откат. `python smoke.py 15` проверяет контейнер после выпуска. При push и pull request [CI](.github/workflows/ci.yml) запускает тесты, обучение с gate, сборку и smoke-test.

## Мониторинг и откат

После двух выпусков previous указывает на предыдущего champion. Переключение пересоздаёт API и проверяет ответ.

```bash
python smoke.py 45
docker compose logs --tail 5 api
docker compose logs --no-log-prefix api | python monitor.py
bash switch.sh previous
bash switch.sh champion
```

## Диагностика и ограничения

| Симптом | Действие |
|---|---|
| DAG отсутствует | Проверить `docker compose exec airflow-scheduler airflow dags list-import-errors` |
| 503 | Проверить алиас в MLflow, повторить `bash switch.sh champion` |
| 422 или 413 | Проверить 12 полей по Swagger и лимит 4096 байт |

Изменение статуса не доказывает погашения долга или эффекта взыскания. Стенд предназначен для доверенной локальной среды. Сохраните .env и тома при перезапуске.

[Паспорт проекта](project_passport.md)
