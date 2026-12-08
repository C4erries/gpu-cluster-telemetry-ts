# Контекст проекта и карта 14 лабораторных работ (`Alibaba Cluster Trace GPU v2026`)

## 1. Общие правила и стек
- **Единый датасет:** `Alibaba cluster-trace-gpu-v2026` (Serverless GPU Infrastructure, утверждённый непрерывный горизонт **121 день / 2 904 часа**, `day = 0..120`), подготовленный в виде 5 чистых CSV-витрин в `data/processed/`.
- **Стек ноутбуков (чистый Python):** `pandas`, `numpy`, `scipy`, `matplotlib`, `statsmodels`, `scikit-learn`, `xgboost`, `torch`. Без `R`/`rpy2`, без `MXNet`, без `TensorFlow`, без `cesium`/`tsfresh`/`dtaidistance`/`pyarrow`.
- **Совместимость `pandas 2.2+` / `3.x`:** частоты `'h'`, `'min'`, `'ME'`, методы `.ffill()`/`.bfill()`, индексация через `.loc[...]`, явное приведение массивов к `float64`/`int64` перед `statsmodels` и `PyTorch`.
- **Воспроизводимость:** `SEED = 42`, последовательное выполнение `Restart & Run All` без `Traceback`, универсальный загрузчик [`src/data_loader_snippet.py`](../src/data_loader_snippet.py) с локальным поиском и fallback на GitHub Raw.
- **Устройство для нейросетей (гл. 9, 13):** `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")`.

---

## 2. Таблица соответствия всех 16 исходных `.ipynb` и 14 целевых ноутбуков

| № лабы | Исходные файлы в `временные ряды задания/` | Целевой ноутбук в `labs/` | Ключевые методы, модели и правки багов методичек | Витрины CSV |
| :--- | :--- | :--- | :--- | :--- |
| **1** | `Задание 1/Задание 1.ipynb` (+ split-версии `Задание 1_1/Задание1_Python.ipynb`, `Задание1_R.ipynb`) | `labs/задание1.ipynb` | Часовые пояса, нерегулярные сетки, `merge_asof` по конфигам серверов, `ffill`/`bfill`, каузальная vs некаузальная импутация (`MCAR`/`MNAR`) | `alibaba_servers_meta.csv`, `alibaba_server_hourly_sample.csv`, `alibaba_cluster_hourly.csv` |
| **2** | `Задание 2/Задание 2.ipynb` | `labs/задание2.ipynb` | Дескриптивный EDA, распределения/квантили, лаговые диаграммы, ACF/PACF, тесты стационарности (ADF/KPSS), коинтеграция | `alibaba_cluster_hourly.csv`, `alibaba_server_hourly_sample.csv` |
| **2.1** | `Задание 2/Задание 2.1.ipynb` | `labs/задание2.1.ipynb` | 1D/2D тепловые карты (`hour × day`), читаемая диаграмма Гантта интервалов задач (`[start_time, end_time]`), 3D-поверхности нагрузки по пулам | `alibaba_cluster_hourly.csv`, `alibaba_jobs_sample.csv`, `alibaba_workload_windows.csv` |
| **3** | `Задание 3/Задание 3.ipynb` | `labs/задание3.ipynb` | Дискретно-событийная симуляция очередей и состояний (исправление бага с передачей `BETA` и индекса `sp` в `runState`), сверка с `schedule_delay_sec` | `alibaba_jobs_sample.csv`, `alibaba_cluster_hourly.csv` |
| **4** | `Задание 4/lab4.ipynb` | `labs/задание4.ipynb` | Бенчмарк форматов хранения (`CSV`, `CSV.gz`, `SQLite`, `.npy/.npz`, SCD delta-сжатие) внутри `TemporaryDirectory`, random vs sequential access | `alibaba_cluster_hourly.csv`, `alibaba_servers_meta.csv`, `alibaba_server_hourly_sample.csv` |
| **5** | `Задание 5/lab_5.ipynb` | `labs/задание5.ipynb` | Полный порт с `%%R` на `statsmodels`: AR(p), ARIMA, SARIMA, векторная авторегрессия VAR, диагностика остатков и тест Грейнджера | `alibaba_cluster_hourly.csv`, `alibaba_server_hourly_sample.csv` |
| **6** | `Задание 6/Задание 6.ipynb` | `labs/задание6.ipynb` | Пространство состояний: `UnobservedComponents` (`24ч + 168ч`), скрытые марковские модели (HMM / `MarkovRegression` / Viterbi), фильтр Калмана | `alibaba_cluster_hourly.csv` |
| **7** | `Задание 7/Задание 7.ipynb` | `labs/задание7.ipynb` | Массовая генерация признаков (`numpy`/`scipy`: `lombscargle`, квантили, RLE, автокорреляции — без `tsfresh`), FDR (`false_discovery_control`), RFE и отбор лагов | `alibaba_workload_windows.csv`, `alibaba_cluster_hourly.csv` |
| **8** | `Задание 8/Задание 8.ipynb` | `labs/задание8.ipynb` | Классификация нативных профилей `job_type_public` (`RandomForest`, `XGBoost` на эргодических признаках `numpy`/`scipy` без `cesium`; исправление утечки `LabelEncoder`) и кластеризация с DTW | `alibaba_workload_windows.csv` (+ лаги `alibaba_cluster_hourly.csv`) |
| **9** | `Задание 9/Задание 9.ipynb` | `labs/задание9.ipynb` | Многомерные нейросети на `PyTorch` (без `MXNet`): **4 архитектуры (`MLP`, `1D-CNN`, `GRU`, `SimpleLSTNet` — гибрид CNN + GRU + параллельный линейный AR-блок)**, потоковая структура **`RingBuffer`**, метрика **`COR` (эмпирическая корреляция)** и `RMSE/MAE`, нормализация строго по `train` | `alibaba_cluster_hourly.csv` |
| **10** | `Задание 10/Задание 10.ipynb` | `labs/задание10.ipynb` | Бэктестинг (expanding & sliding window CV без утечки), MAE/RMSE/sMAPE/MASE, блочный бутстрап и быстрый Monte Carlo доверительных интервалов | `alibaba_cluster_hourly.csv` |
| **11** | `Задание 11/Задание 11.ipynb` | `labs/задание11.ipynb` | Производительность: отказ от overlapping windows, генераторы / `sliding_window_view`, профилирование памяти (`tracemalloc`) и latency для `Ridge` vs `XGBoost` | `alibaba_cluster_hourly.csv` |
| **12** | `Задание 12/Задание 12.ipynb` | `labs/задание12.ipynb` | Суточная сезонность `s=24` на срезе 2–3 недель: сравнение `SARIMAX (s=24)` и `ARIMA` с экзогенными гармоническими регрессорами (ряды Фурье) | `alibaba_cluster_hourly.csv` |
| **13** | `Задание 13/Задание13.ipynb` | `labs/задание13.ipynb` | Аналоги финансовых метрик (`Return`, `Volatility p95-p05`, `Volume`, исправленный `ScaledVolume`), тест случайного блуждания и корреляция разностей в Python, `PyTorch LSTM` с честным окном `WINDOW_SIZE > 1` | `alibaba_cluster_hourly.csv` |

*(Обзорный файл `Теоретические материалы/Введение в курс Анализ временных рядов и машинное обучение.docx` является вводным теоретическим конспектом.)*

---

## 3. Обязательные методические правила для будущих пакетов
1. **Хронологический сплит `alibaba_workload_windows.csv` в гл. 7–8:** делить окна между `train` и `test` **строго хронологически по полю `day`** (без случайного перемешивания `train_test_split`, чтобы окна одного вычислительного пула из соседних суток не протекали между выборками).
2. **Полное сохранение методических шагов в гл. 12:** при адаптации 12-й лабораторной обязательно сохранить все 4 ключевых шага оригинала: (а) проверку полноты суточных/недельных циклов, (б) сглаживание локальной аномалии средним по 4 **прошлым** шагам (строго без упреждения / утечки), (в) демонстрацию «ловушки `acf()`» (дефолтный максимальный лаг `Statsmodels`/`R` vs увеличенный `nlags=48`, раскрывающий суточную волну `s=24`) и (г) сезонное дифференцирование `diff(24)`.
