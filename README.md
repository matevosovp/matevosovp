# Павел Матевосов

**Data Scientist · ML Engineer**

[Kaggle](https://www.kaggle.com/mapoffoulfell/) · [Telegram](https://t.me/SapientiaVincit) · [Email](mailto:pmatevosov@yandex.ru) · [Все проекты](https://github.com/matevosovp/matevosovp/blob/main/projects/README.md)

Работаю с табличными данными и рекомендательными системами. Строю модели, проверяю их на отложенных данных и разрабатываю API для прогнозов.

В соревновании Kaggle Playground Series S5E5 занял **163-е место из 4 316**.

## Избранные проекты

### [Прогнозирование исхода матча по игровым данным](https://github.com/matevosovp/match-outcome-prediction)

В командном проекте на данных Dota 2 отвечал за признаки, сравнение моделей и настройку CatBoost. Рассчитал преимущество команд по золоту, опыту и уровню героев. На 39 655 матчах средний ROC-AUC составил **0,83575 у CatBoost** и 0,82969 у логистической регрессии.

[Ноутбук](https://github.com/matevosovp/match-outcome-prediction/blob/main/Dota2winnerPrediction.ipynb) · [Расчёт признаков](https://github.com/matevosovp/match-outcome-prediction/blob/main/dota_predictor/features.py) · [Проверка моделей](https://github.com/matevosovp/match-outcome-prediction/blob/main/dota_predictor/evaluation.py)

### [Рекомендации товаров для интернет-магазина](https://github.com/matevosovp/ecommerce-recommender)

Сравнил четыре алгоритма на 2,76 млн событий. На последних 14 днях данных у 509 покупателей лучше всего сработали рекомендации по истории. **Recall@10 составил 0,0982** против 0,0128 у популярных товаров. Для покупателей с историей от двух до четырёх товаров точнее оказался гибридный алгоритм.

[Результаты по группам](https://github.com/matevosovp/ecommerce-recommender/blob/main/artifacts/reports/evaluation_summary.json) · [SQL-запрос для воронки покупок](https://github.com/matevosovp/ecommerce-recommender/blob/main/sql/purchase_funnel.sql) · [API](https://github.com/matevosovp/ecommerce-recommender/blob/main/app/service.py)

### [Рекомендации банковских продуктов](https://github.com/matevosovp/bank-product-recommender)

По ежемесячным данным клиентов прогнозировал, какие продукты они подключат в следующем месяце. На тесте CatBoost получил **MAP@3 0,6527**, рекомендации по популярности получили 0,5753. Метрика учитывает клиентов, которые подключили хотя бы один новый продукт.

[Построение целевой переменной](https://github.com/matevosovp/bank-product-recommender/blob/main/src/features/target_builder.py) · [Расчёт метрик](https://github.com/matevosovp/bank-product-recommender/blob/main/src/models/evaluate.py) · [Результаты по этапам](https://github.com/matevosovp/bank-product-recommender/blob/main/models/model_metadata.json)

### [Оценка стоимости квартир](https://github.com/matevosovp/real-estate-price-api)

Подготовил витрину по 119 522 объектам, настроил учёт экспериментов в MLflow и развернул API локально. В Grafana вывел частоту запросов, ошибки и время ответа. В [локальном замере](https://github.com/matevosovp/real-estate-price-api/blob/main/examples/benchmark.json) на 100 последовательных запросах **p95 составил 3,35 мс**.

[Airflow и DVC](https://github.com/matevosovp/Airflow-project) · [MLflow](https://github.com/matevosovp/Mlflow-project) · [Сервис и мониторинг](https://github.com/matevosovp/real-estate-price-api) · [Дашборд](https://github.com/matevosovp/real-estate-price-api/blob/main/dashboard.jpg)

## Ещё примеры кода

[Модерация текстов](https://github.com/matevosovp/matevosovp/blob/main/portfolio/text_moderation.py) · [Поиск похожих изображений](https://github.com/matevosovp/matevosovp/blob/main/portfolio/clip_search.py) · [Регрессия с PyTorch](https://github.com/matevosovp/matevosovp/blob/main/portfolio/star_regression.py) · [Прогнозирование временных рядов](https://github.com/matevosovp/matevosovp/blob/main/portfolio/forecast.py)

<details>
<summary>Как запустить тесты примеров</summary>

В чистом окружении Python 3.11 из корня репозитория `matevosovp` выполните

```bash
python -m pip install -r requirements.txt pytest
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pytest -q
```

Для тестов используются синтетические данные. Инструкции для работы с исходными данными есть в [карте проектов](https://github.com/matevosovp/matevosovp/blob/main/projects/README.md).

</details>
