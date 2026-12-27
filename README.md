# Graph EVT Agent

**[Русский](#русский) · [English](#english) · [Математика / Math](#математика--math)**

Python-библиотека, которая отвечает на два вопроса об экстремальном событии в
многоканальном временном ряду: **«когда?»** (момент начала по теории
экстремальных значений, POT/GPD) и **«где?»** (распределение вероятности
узла-источника на графе зависимостей, построенном только по фону). Агенты LLM
(Mistral или любой свой клиент) рецензируют результат и пишут отчёт, но **не
меняют чисел**. С версии 0.3.0 каждый математический метод — вейвлеты, DFA,
синхронность Курамото, пороги POT и GEV, правила событий, меры «где» — это
**инструмент агента**, а расчёт идёт по одной процедуре из десяти шагов,
замороженной до чтения данных. Три рабочих примера (мозг, двигатель, рынок)
воспроизводят опубликованные числа.

A Python library that answers two questions about an extreme event in a
multichannel time series: **"when?"** (onset time from extreme value theory,
POT/GPD) and **"where?"** (a probability distribution over source nodes on a
dependence graph learned from the background only). LLM agents (Mistral or any
client of your own) review the result and write a report, but **never change the
numbers**. Since 0.3.0 every mathematical method (wavelets, DFA, Kuramoto synchrony, POT and GEV
thresholds, event rules, "where" measures) is a **tool of the agent**, and a run follows one
ten-step procedure that is frozen before the data is read. Three worked examples (brain, engine,
market) reproduce published numbers.

> Редкое наблюдение не обязательно патология, ребро графа не доказывает
> причинную связь, а первый измеривший отклонение датчик может не быть
> физическим источником.
> A rare observation is not necessarily a pathology, a graph edge is not a causal
> link, and the first sensor to register a deviation need not be the physical
> source.

```mermaid
flowchart LR
  SPEC["0 · spec frozen, hashed<br/>input.inspect"] --> S1["1 · indicators<br/>wavelet · DFA · rhythm ·<br/>Kuramoto R(t) · Mahalanobis · common mode"]
  S1 --> S2["2 · clean background<br/>artifact mask"]
  S2 --> S3["3 · scale<br/>robust z · recent past"]
  S3 --> S4["4 · smooth + aggregate<br/>over the graph's nodes"]
  S4 --> S5["5 · EVT threshold<br/>GEV blocks · POT · Šidák"]
  S5 --> S6["6 · event rule<br/>r in a row · rescue · decluster"]
  S6 --> WHEN(["«когда / when»"])
  S6 --> S7["7 · calibration<br/>observed vs nominal γ"]
  WHEN --> S8["8 · where per unit<br/>latency · footprint · residual z"]
  S8 --> S9["9 · where on the graph<br/>cascade · rank_sources · GNN vs empty graph"]
  S9 --> WHERE(["«где / where»"])
  WHERE --> S10["10 · report: trace + evidence<br/>LLM reviewers check numbers"]
```

`GraphEVTPipeline` (0.1–0.2) is one preset of this procedure (`ProcedureSpec.legacy_v02`) and keeps working unchanged.

Подробнее / More: [`docs/PROCEDURE.md`](docs/PROCEDURE.md) (процедура, математика
каждого шага, «когда и где» на графе, EN), [`examples/`](examples) (три рабочих
примера с ожидаемыми числами / three worked examples with expected numbers),
[`docs/OVERVIEW.md`](docs/OVERVIEW.md) (обзор возможностей, EN),
[`docs/PIPELINE.md`](docs/PIPELINE.md) (конвейер, инструменты и агенты, EN),
[`docs/STORY.md`](docs/STORY.md) (история использования, RU),
[`notebooks/`](notebooks) (исполненные ноутбуки 01–09: 06 — инструменты и процедура,
07–09 — двигатель, рынок, мозг), [`CHANGELOG.md`](CHANGELOG.md) (изменения по
версиям / release notes).

---

## Русский

### Что умеет библиотека

| Задача | Где в коде | Что возвращает |
|---|---|---|
| Проверка и приведение входа | `InputInspector`, `load_timeseries` | `[время, канал]`, профиль 1-D / n-D |
| «Когда»: детекция по POT/GPD | `evt.detect`, `evt.find_events` | момент $\hat t$, порог, индикатор, все эпизоды записи |
| Гипотеза графа по фону | `GraphConfig`, `graph.build_graph` | матрица зависимости $D$, рёбра, диагностика |
| «Где»: прозрачное ранжирование | `localization.rank_sources` | $P(s)$ по узлам и признаки узлов |
| Одномерный ряд: граф окон | `TemporalGraphConfig`, `build_temporal_graph` | окна как узлы, взвешенные рёбра, контекст начала |
| Одномерный ряд: EVT с DFA и уточнение начала (с 0.2.0) | `DFAOnsetConfig`, `detect_dfa`, `refine_onset` | тревога по DFA-индикатору, правило объединения с амплитудой, уточнённое начало $\hat t$ |
| Разметка эпизодов | `EpisodeLabeler` | manual / pseudo / abstained |
| Обучение GNN и GAT | `ProcessModelTrainer`, `GraphProcessModel` | модели на NumPy, кривые качества, Top-1 / MRR / NLL |
| Оценка набора случаев | `EvaluationOrchestrator` | hit / miss / early_alarm / false_alarm, ранги источника |
| Агенты-рецензенты | `agents.EVTAgentTeam` | отчёт, проверка чисел, вердикт и расхождение |
| Синтетика с известной истиной | `graph_evt_agent.synthetic` | ряды с известными $t^{*}$ и $s^{*}$ |
| Инструменты агента и процедура (с 0.3.0) | `default_registry`, `ProcedureSpec`, `ProcedureAgent`, `SpecAdvisor` | план, хеш плана, трасса вызовов, свидетельства для рецензентов |
| Три рабочих примера (с 0.3.0) | `presets`, `worked_examples`, `datasets` | данные с проверкой контрольных сумм, числа, сверка с `expected.json` |

Зависимости ядра — только `numpy` и `scipy`. Python ≥ 3.10.

### Процедура, инструменты агента и три примера (с 0.3.0)

Каждый метод — это зарегистрированный инструмент с описанием параметров. Агент
(`ProcedureAgent`) выполняет план из вызовов инструментов (`ProcedureSpec`). План
хешируется до чтения данных, а каждый вызов записывается в трассу. LLM может
**предложить** план (`SpecAdvisor`), видя только схему инструментов и фон, но числа
дают только инструменты.

| Шаг | Что делает | Инструменты |
|---|---|---|
| 0 | вход, план | `input.inspect`, `data.*` |
| 1 | индикаторы | `signal.bandpass`, `signal.ar_fit`/`ar_innovations`, `indicator.wavelet_energy`, `indicator.dfa`, `indicator.log_spectrum`, `indicator.rhythm_peak`, `indicator.kuramoto_order`, `indicator.mahalanobis`, `indicator.common_mode` |
| 2 | чистый фон | `background.artifact_mask` |
| 3 | шкала | `scale.robust_z`, `scale.standard_z`, `scale.recent_past` |
| 4 | сглаживание, свёртка по узлам | `smooth.trailing_mean`, `aggregate.over_units` |
| 5 | EVT-порог | `threshold.gev_block`, `threshold.pot`, `threshold.sidak` |
| 6 | правило события | `events.any_above`, `events.runs`, `events.alarms`, `events.exceedances`, `events.rescue`, `events.decluster` |
| 7 | калибровка | `calibration.run_probability`, `calibration.exceedance_curve` |
| 8 | «где» по единицам | `where.latency`, `where.thresholds`, `where.footprint`, `where.residual_z`, `where.agreement`, `where.sign_test` |
| 9 | «где» на графе | `graph.scalp`, `graph.groups`, `graph.build`, `where.cascade`, `where.rank_sources`, `model.gnn_gat`, `model.occlusion`, `graph.value` |

```python
from graph_evt_agent import ProcedureAgent, default_registry
from graph_evt_agent.presets import engine_cmapss

registry = default_registry()
print(registry.names())                       # все инструменты
registry.call("threshold.pot", x_background, u_q=0.9, gamma=0.998)   # один вызов, с проверкой параметров
agent = ProcedureAgent(engine_cmapss())       # план заморожен: agent.frozen_hash
run = agent.run({"X": sensors})               # run.outputs, run.trace, run.evidence()
```

Свой инструмент: `registry.register(Tool("family.name", step, "что делает", fn, inputs, outputs, {"p": Param("float", 0.5)}))`.

**Три рабочих примера** ([`examples/`](examples), ноутбуки 07–09). Каждый воспроизводит числа из `expected.json`.

| Пример | Событие | Точка | Индикатор «когда» | Порог | Результат |
|---|---|---|---|---|---|
| [двигатель, C-MAPSS FD001](examples/engine_cmapss) | приближение к отказу | цикл | расстояние Махаланобиса (Ледуа — Вульф) | GEV блоков по 3, γ 0,99, 2 подряд; POT 0,8/0,999, 3 подряд | 100/100 и 99/100 двигателей; ложные тревоги на исправных циклах 35 и 7 из 100 |
| [рынок, S&P 500](examples/market_sp500) | день экстремальной потери | торговый день | −средняя доходность (общая мода) | POT 0,9/0,998, r = 1 | 7 дней при ожидаемых 1,5 |
| [мозг, Siena PN13-3](examples/brain_siena) | приступ | секунда | 8 семейств по каналам (DWT, ритм, DFA) + R(t) Курамото по полушариям | GEV блоков, γ 0,99 по Шидаку, 10 подряд | приступ найден через +9 с; 37 событий совпадают с детектором диссертации |

**«Когда» и «где» на графе.** Система — это граф: узлы — каналы, датчики или акции,
рёбра — гипотеза о распространении, построенная только по фону.
- «Когда» — это чтение графа целиком во времени: медиана по узлам, расстояние
  Махаланобиса (его матрица точности — взвешенный граф частных корреляций), общая
  мода или синхронность группы узлов R(t).
- «Где» — это чтение отдельных узлов в момент события, от простого к сложному:
  1. меры по узлам без графа (латентность, след, остаток сверх общей моды);
  2. каскад вовлечения по рёбрам;
  3. прозрачное ранжирование `rank_sources`;
  4. GNN/GAT, всегда в паре с пустым графом (`graph.value`).
- Итог трёх примеров:
  - «когда» решено во всех трёх;
  - меры «где» без графа согласованы во всех трёх (ρ > 0: 29 из 35 приступов, 99 из
    100 двигателей, 4 из 4 эпизодов);
  - независимая разметка подтверждает «где» только для двигателя (ГНС 87 из 100
    против 56 у большинства);
  - на ЭЭГ скальпа сторона очага угадывается на уровне случая (10 из 22);
  - ни одна гипотеза рёбер пока не превзошла пустой граф.

Подробно — [`docs/PROCEDURE.md`](docs/PROCEDURE.md), §11.

**Чего числа не говорят.**
- Редкость — не патология.
- Ребро графа — не причинная связь.
- Согласие двух мер «где» показывает согласованность ответа, а не его верность.
- Первый пересёкший порог узел может не быть физическим источником.

### Установка

```bash
git clone https://github.com/D2718281828nis/Graph-EVT-agent.git
cd Graph-EVT-agent
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .            # ядро
python -m pip install -e '.[edf]'     # чтение EDF/EDF+/BDF (pyEDFlib)
python -m pip install -e '.[viz,progress]'  # графики и progress bar
python -m pip install -e '.[llm]'     # клиент Mistral
python -m pip install -e '.[dev]'     # всё для разработки; затем: pytest
```

### Использование пакета вне репозитория

Чтобы вызывать библиотеку из своего проекта, клонировать репозиторий не нужно:
пакет `graph-evt-agent` ставится в любое окружение Python ≥ 3.10 прямо из GitHub
как обычная зависимость.

```bash
# текущая версия ветки main
python -m pip install "graph-evt-agent @ git+https://github.com/D2718281828nis/Graph-EVT-agent.git@main"

# с дополнительными зависимостями (edf, viz, progress, llm, notebooks)
python -m pip install "graph-evt-agent[edf,viz] @ git+https://github.com/D2718281828nis/Graph-EVT-agent.git@main"

# воспроизводимо: закрепить коммит релиза 0.2.0
python -m pip install "graph-evt-agent @ git+https://github.com/D2718281828nis/Graph-EVT-agent.git@3f62dff0165e2fbfb8a9d9b9e8921ba610278b16"
```

Запись зависимости в своём проекте:

```text
# requirements.txt
graph-evt-agent[edf] @ git+https://github.com/D2718281828nis/Graph-EVT-agent.git@3f62dff0165e2fbfb8a9d9b9e8921ba610278b16
```

```toml
# pyproject.toml
[project]
dependencies = [
  "graph-evt-agent[edf] @ git+https://github.com/D2718281828nis/Graph-EVT-agent.git@3f62dff0165e2fbfb8a9d9b9e8921ba610278b16",
]
```

```bash
uv add "graph-evt-agent @ git+https://github.com/D2718281828nis/Graph-EVT-agent.git"           # uv
poetry add "git+https://github.com/D2718281828nis/Graph-EVT-agent.git#3f62dff0165e2fbfb8a9d9b9e8921ba610278b16"  # Poetry
```

Без доступа к GitHub (закрытый контур, сервер без сети): соберите колесо на
машине с копией репозитория и перенесите файл.

```bash
python -m pip wheel . --no-deps -w dist            # → dist/graph_evt_agent-0.3.0-py3-none-any.whl
python -m pip install dist/graph_evt_agent-0.3.0-py3-none-any.whl   # на целевой машине
python -m pip install /путь/к/Graph-EVT-agent      # или прямо из локальной папки
```

В Jupyter: `%pip install "graph-evt-agent[notebooks] @ git+https://github.com/D2718281828nis/Graph-EVT-agent.git"`,
затем перезапустите ядро. Проверка установки:

```bash
python -c "import importlib.metadata as m, graph_evt_agent; print(m.version('graph-evt-agent'))"   # 0.3.0
```

Минимальный скрипт в своём проекте (CSV, EDF, массив `[время, канал]` или `DataFrame`):

```python
from graph_evt_agent import (DFAOnsetConfig, EVTConfig, GraphConfig, GraphEVTPipeline,
                             load_timeseries)

data = load_timeseries("recording.csv")          # первые baseline_size строк — чистый фон
pipeline = GraphEVTPipeline(
    EVTConfig(baseline_size=400, top_k=3, persistence=3),
    GraphConfig(method="partial", edge_rule="topk", top_k_edges=2),   # для n-D
    onset=DFAOnsetConfig(),                                           # действует только на 1-D
)
run = pipeline.run_detailed(data)

print(run.plan.route, run.plan.stop_reason)
if run.detection.detected:
    print("когда (амплитуда):", run.detection.time_index)
if run.ranking is not None:
    print("где:", run.input_profile.channel_names[run.ranking.source])
if run.onset is not None:
    print("начало (DFA):", run.onset.onset_time, run.onset.method)
```

Что важно знать:

* устанавливается только пакет `graph_evt_agent`; `notebooks/`, `scripts/`,
  `tests/` и `docs/` остаются в репозитории — для них нужен клон;
* публичный API — имена из `graph_evt_agent.__all__` и модуль
  `graph_evt_agent.synthetic`; функции с подчёркиванием (`_ar_innovations` и т. п.)
  внутренние и могут меняться без предупреждения;
* ядро требует только `numpy` и `scipy`; `pyEDFlib`, `matplotlib`, `tqdm`,
  `mistralai` нужны лишь для соответствующих дополнений `[edf]`, `[viz]`,
  `[progress]`, `[llm]`;
* ключ Mistral передаётся через переменную окружения `MISTRAL_API_KEY` или
  менеджер секретов, а не в коде;
* PyPI не принимает пакеты с зависимостями по прямой ссылке (`@ git+…`): если
  ваш проект публикуется в PyPI, укажите `graph-evt-agent` как дополнительную
  зависимость или поставляйте колесо вместе с проектом.

### Быстрый старт: синтетика с известным ответом

Данные не нужны: генератор создаёт кольцо из 6 каналов, где в канале `ch2` в
момент 420 зарождается всплеск и расходится по соседям.

```python
from graph_evt_agent import EVTConfig, GraphConfig, GraphEVTPipeline
from graph_evt_agent.synthetic import make_propagation_episode

episode = make_propagation_episode(n_channels=6, source=2, seed=1)
pipeline = GraphEVTPipeline(
    EVTConfig(baseline_size=400, tail_quantile=0.95, alarm_probability=0.999,
              top_k=3, persistence=3),
    GraphConfig(method="partial", edge_rule="topk", top_k_edges=2),
)
run = pipeline.run_detailed(episode.as_input())

names = run.input_profile.channel_names
print("истина:", episode.event_time, names[episode.source])      # 420 ch2
print("когда:", run.detection.time_index)                         # 420
print("где:", names[run.ranking.source])                          # ch2
print("маршрут:", run.plan.route, "остановка:", run.plan.stop_reason)
```

Для одного канала (`make_univariate_episode`) тот же конвейер найдёт момент, но
вернёт `graph=None`, `ranking=None` и причину `single_channel_cannot_localize`:
по одному датчику источник не идентифицируем (см. [М2](#2-можно-ли-ответить-где--is-where-answerable)).

### Свои данные: CSV и EDF

```python
from graph_evt_agent import load_timeseries, TimeSeriesInput, InputConfig

source = load_timeseries("episode.csv")                         # wide CSV
source = load_timeseries("episode.csv", time_column="sample_time", delimiter=";")
source = load_timeseries("record.edf")                          # также .bdf
source = TimeSeriesInput(values=X, timestamps=t, channel_names=("A1", "A2", "A3"))
```

Принимаются также `list`/`numpy.ndarray` (1-D или 2-D), `dict[str, sequence]` и
pandas-подобные `DataFrame`. **Главное требование: первые `baseline_size`
отсчётов — чистый фон до события.** Порог, нормировка и граф строятся только по
нему.

**CSV (wide):** одна строка — один момент времени, один столбец — один канал.

```csv
timestamp,A1,A2,A3
0.000,12.1,8.0,-0.2
0.005,12.4,8.1,-0.1
```

1. Заголовки непустые и уникальные.
2. Столбец `timestamp`, `time`, `datetime` или `date_time` считается временем;
   другое имя передайте как `time_column=...`.
3. Время — число или ISO-8601, строго возрастает, без дублей, по умолчанию с
   постоянным шагом.
4. Остальные ячейки — числа с точкой; пустая ячейка — `NaN`, обработка по
   `InputConfig.missing` (`error` по умолчанию, `drop_rows`, `interpolate`).
5. Формат long (`timestamp,channel,value`) не поддерживается — переведите в wide.
6. После фона должен остаться хотя бы один отсчёт.

**EDF/EDF+/BDF** (через `pyEDFlib`): каждый сигнал — канал, `label` — имя.
Нужны одинаковая частота и длина всех каналов и отсутствие пропусков; скрытого
ресемплирования нет. Время — `sample / sampling_frequency`, в секундах.

Интерполяция (`missing="interpolate"`) смотрит по обе стороны пропуска; для
строго причинного сценария оставьте `missing="error"` и импутируйте заранее.

### Полный запуск и результат

```python
from graph_evt_agent import EVTConfig, GraphConfig, GraphEVTPipeline, InputConfig

pipeline = GraphEVTPipeline(
    EVTConfig(baseline_size=5_000, tail_quantile=0.95, alarm_probability=0.999,
              top_k=3, persistence=5),
    GraphConfig(method="ensemble", dfa_scales=(8, 16, 32, 64),
                wavelet_periods=(8.0, 16.0, 32.0), surrogate_count=199, random_state=42),
    input_config=InputConfig(missing="error"),
    verbose=True,                       # progress bar по шагам планировщика
)
run = pipeline.run_detailed("episode.csv")
```

| Поле `run` | Содержимое |
|---|---|
| `input_profile` | тип входа (1-D / n-D), имена каналов, частота, пропуски |
| `plan` | маршрут, стационарность фона, выполненные шаги, `stop_reason` |
| `detection` (`EVTDetection`) | `detected`, `time_index` $=\hat t$, `alarm_threshold`, `indicator`, медиана и масштаб фона |
| `graph` (`GraphResult`) | `adjacency`, `dependence` $=D$, `method`, `diagnostics` (α DFA, лаги, суррогатные пороги, …) |
| `ranking` (`SourceRanking`) | `node_ids` по убыванию, `probabilities`, `features` = `[peak, energy, latency, degree, neighbor]`, `source` |
| `process` | вероятности GNN и GAT и матрица внимания, если передана `process_model` |

Совместимый короткий вызов: `detection, graph, ranking = pipeline.run(source)`.

### Выбор гипотезы графа

Граф — **гипотеза** о том, по каким путям могло идти событие. Он строится
только по фону и замораживается до анализа события. Мера зависимости и правило
рёбер — параметры одного `GraphConfig`; формулы — в разделе
[М3](#3-гипотеза-графа--graph-hypothesis).

| `method` | Мера | Когда уместна |
|---|---|---|
| `ar` | корреляция AR-инноваций | стационарный фон |
| `dfa` | кросс-DFA: детрендированная ковариация + близость показателей α | нестационарный фон, тренды |
| `kuramoto` | фазовая синхронность по вейвлетам Морле + суррогатный тест | ритмические сигналы |
| `ensemble` | пересечение рёбер `dfa` и `kuramoto` | консервативный граф для нестационарного фона |
| `auto` | `ar` при стационарном фоне, иначе `ensemble` | быстрый старт; для науки выберите метод заранее |
| `corr` | $\lvert\mathrm{corr}\rvert$ при нулевом сдвиге | контроль, «наивный» граф |
| `partial` | частная корреляция | убрать рёбра через посредника (цепочка $a-b-c$) |
| `xcorr`, `pwxcorr` | лаговая и выбеленная (на AR-инновациях) кросс-корреляция | связи с задержкой |
| `granger` | условная причинность по Грейнджеру | задержки + отсев двухшаговых путей; нужен длинный фон |

| Параметр | Действие |
|---|---|
| `edge_rule="threshold"`, `edge_threshold` | ребро при $D_{ij}\ge$ порога (по умолчанию) |
| `edge_rule="topk"`, `top_k_edges` | $k$ сильнейших партнёров каждого узла, объединение |
| `surrogate_test=True` (`corr`, `xcorr`, `pwxcorr`) | ребро только выше квантиля циклических сдвигов каналов |
| `prune_indirect=True`, `lag_tolerance` (`xcorr`, `pwxcorr`) | убрать ребро, объяснимое двухшаговым путём с согласованной задержкой |
| `max_lag`, `lag_step`, `ridge` | окно лагов `xcorr`/`pwxcorr` и регрессия `granger` |

При значениях по умолчанию `ar`, `dfa`, `kuramoto`, `ensemble`, `auto` побитово
совпадают с прежней реализацией (72 из 72 сравнений). Недопустимые сочетания
отклоняются при создании `GraphConfig`.

### Одномерный ряд: граф окон

Для одного канала узлы — перекрывающиеся окна, а ответ на «где» становится
временным: какое окно содержит начало события.

```python
from graph_evt_agent import TemporalGraphConfig, build_temporal_graph

graph = build_temporal_graph(series, TemporalGraphConfig(
    baseline_size=400, window_size=32, stride=8,
    edge_method="wavelet",     # neighborhood | dfa | wavelet | ar
    prune="knn", prune_k=3,    # none | threshold | knn | mst | disparity
    context=("ar", "wavelet", "dfa"), ar_order=8,   # признаки «начала события»
))
print(graph.features.shape, graph.feature_names, graph.density)
```

Контекстные признаки смотрят на `max(context_horizons)` отсчётов вперёд, поэтому
оценка ретроспективная. Для обучения: `univariate_graph_episode(series, event_time, config)`
или `ProcessModelTrainer(...).train_1d(...)`.

### Одномерный ряд: EVT с DFA (с 0.2.0, по выбору)

У амплитудного EVT на одном канале два слепых пятна:

* **позднее начало** — правило устойчивости требует $r$ превышений подряд, и
  начало серии $\tau_r-r+1$ отстаёт от $t^{*}$, когда событие нарастает медленно
  (смещение — в [М1](#1-когда-potgpd-и-правило-устойчивости--when-potgpd-and-persistence));
* **смена «текстуры»** — событие, которое меняет масштабирование (показатель
  Хёрста) сильнее, чем амплитуду, пропускается или ловится поздно.

`DFAOnsetConfig` добавляет к маршруту 1-D причинный DFA-индикатор со своим
порогом POT/GPD, правило объединения с амплитудной тревогой и уточнение начала
по контрасту DFA-статистики до и после момента $\tau$. Формулы — в
[М1b](#1b-dfa-на-одном-канале--dfa-on-one-channel).

```python
from graph_evt_agent import DFAOnsetConfig, EVTConfig, GraphEVTPipeline
from graph_evt_agent.synthetic import make_hurst_burst_episode

# всплеск 2σ фрактального шума с H = 0,9 на периодическом фоне, t* = 440
episode = make_hurst_burst_episode(baseline_size=400, magnitude=2.0, delta_hurst=0.4,
                                   background="periodic", seed=42)
run = GraphEVTPipeline(EVTConfig(400, top_k=1, persistence=3),
                       onset=DFAOnsetConfig()).run_detailed(episode.values[:, 0])

print(run.plan.completed_actions)   # (..., 'detect_evt', 'detect_dfa', 'refine_onset')
print(run.detection.detected)       # False — амплитудный EVT всплеск не увидел
print(run.onset.alarm_time, run.onset.decision_time)   # 506 508 — тревога DFA
print(run.onset.onset_time, run.onset.method)          # 443 dfa — начало, t* = 440
```

`run.detection` — прежний амплитудный результат без изменений; новое лежит в
`run.onset` (`OnsetEstimate`): `alarm_time` (начало серии объединённой тревоги),
`decision_time` ($\tau_r$, момент решения), `onset_time` ($\hat t$), `accepted`,
`method` (`dfa`, `persistence_correction` или `no_alarm`), кривая `contrast` по
`search_times` и `run.onset.detection` (`DFADetection`: оба индикатора, оба
порога, `amplitude_time`, `dfa_time`, `alarm_probabilities`). «Обнаружено» на этом
маршруте означает объединённую тревогу выбранного правила, поэтому событие,
которое видит только DFA, всё равно приводит к `single_channel_cannot_localize`,
а не к `no_evt_detected`.

| Параметр `DFAOnsetConfig` | По умолчанию | Смысл |
|---|---|---|
| `scales` | `(4, 8, 16)` | длины блоков DFA $s$ внутри окна |
| `window` | `64` | скользящее окно $w$, не меньше `4 * max(scales)` |
| `ar_order` | `8` | AR-отбеливание по фону перед DFA; `0` — выкл. |
| `statistic` | `"fluctuation"` | $S_t$: среднее $\log F(s)$; `"alpha"` — наклон DFA; `"both"` — большее из двух $z$ |
| `rule` | `"either"` | `"amplitude"`, `"dfa"`, `"either"` (первая из двух тревог, поправка Шидака), `"both"` (обе в пределах $w$ отсчётов) |
| `tail_quantile`, `alarm_probability`, `persistence` | `0.95`, `0.999`, `3` | POT/GPD и правило устойчивости для $D_t$, как в `EVTConfig` |
| `lookback` | `128` | насколько далеко назад от тревоги искать начало |
| `refine` | `True` | уточнять начало после тревоги |
| `calibration` | `"bootstrap"` | порог по независимым окнам из бутстрепа AR-инноваций фона; `"baseline"` — по перекрывающимся окнам фона (только для сравнения) |
| `n_bootstrap`, `random_state` | `2000`, `0` | размер и затравка бутстрепа (результат детерминирован) |

Фон должен быть не короче `config.min_baseline()` = `ar_order + 2·window + 20`
(при `refine=False` — `ar_order + window + 19`); по умолчанию 156 отсчётов, иначе
`GraphEVTPipeline` выдаёт `ValueError`.

**Какое правило выбрать.** `"either"` — когда событие может проявиться и
амплитудой, и текстурой; `"dfa"` — когда интересна только смена
масштабирования; `"both"` — когда важнее мало ложных тревог, чем чувствительность;
`"amplitude"` + `refine=True` — когда нужен прежний детектор, но более точное
начало. Для коротких импульсов (короче окна) берите `refine=False` или
`rule="amplitude"`: контраст плоский, и уточнение уводит начало раньше истинного.

**Функции нижнего уровня** (без конвейера):

```python
from graph_evt_agent import detect_dfa, refine_onset, rolling_dfa, energy_cusum_onset

evt, config = EVTConfig(400, top_k=1, persistence=3), DFAOnsetConfig(rule="dfa")
detection = detect_dfa(x, evt, config)          # DFADetection
onset = refine_onset(x, detection, evt, config) # OnsetEstimate
rolling = detection.rolling                     # RollingDFA: log F(s), α, S_t, инновации
cusum_t = energy_cusum_onset(x, 400, detection.alarm_time, detection.decision_time)  # конкурент
```

С `onset` `EvaluationOrchestrator` дополнительно считает ошибку начала
(`onset_error`, `onset_within_8`, `onset_within_16`), задержку тревоги и частоты
обнаружения / ранних / ложных тревог по каждому правилу, а `EVTAgentTeam`
получает блок `onset` в сводке. Без `onset` (по умолчанию) и на маршруте n-D
результаты совпадают с 0.1.0. Пошаговый разбор — ноутбук
[`05_dfa_evt_1d.ipynb`](notebooks/05_dfa_evt_1d.ipynb); полный бенчмарк с
подбором параметров на отдельных затравках — `python scripts/benchmark_dfa_onset.py`
(пишет `docs/benchmarks/dfa_onset.md`).

**Ограничения.** Индикатор строится по перекрывающимся окнам, поэтому
превышения идут кластерами и формула $\mathrm{ARL}_0$ не работает — частоту
ложных тревог измеряйте на заведомо нормальном участке. На малых масштабах
$\log F(s)$ близок к дисперсии после удаления тренда, и простой CUSUM по энергии
инноваций уточняет начало не хуже DFA. Уточнение использует до $w-1$ отсчётов
после тревоги, т. е. оно не онлайн. Поправка Шидака предполагает независимость
двух индикаторов, а они видят одни и те же отсчёты.

### Разметка эпизодов, обучение GNN/GAT, оценка

```python
from graph_evt_agent import (
    EpisodeLabeler, EvaluationCase, EvaluationOrchestrator, GraphLearningConfig,
    ProcessModelTrainer,
)
from graph_evt_agent import visualization as viz

# 1) все эпизоды каждой записи → признаки узлов + граф фона + метка
labels = EpisodeLabeler(pipeline, verbose=True).label(
    {"rec1": source1, "rec2": source2},
    annotations={"rec1": [(12_340, "A3")]},   # ручные метки (момент, канал)
)
print(labels.summary())                        # manual / pseudo / abstained

# 2) GNN и GAT с разбиением по записям и кривыми качества
report = ProcessModelTrainer(GraphLearningConfig(epochs=300), verbose=True).train(labels)
viz.plot_training_report(report).savefig("training.png")
report.model.save("graph_process_model.npz")

# 3) оценка смешанного набора 1-D и n-D
trained = GraphEVTPipeline(evt_config, graph_config, process_model=report.model)
evaluation = EvaluationOrchestrator(trained, verbose=True).evaluate([
    EvaluationCase(test_nd, event_time=5_210, source="A3"),
    EvaluationCase(test_1d, event_time=7_020),
])
print(evaluation.summary())
```

Псевдометки лишь копируют прозрачный ранжировщик и явно помечаются; качество
оценивайте только по ручной разметке. `verbose=2` показывает вложенные этапы,
`progress_callback=fn` передаёт `ProgressEvent` в GUI или логгер.

### Агенты-рецензенты (Mistral или свой клиент)

```python
from graph_evt_agent import EVTConfig, GraphEVTPipeline
from graph_evt_agent.agents import EVTAgentTeam, MistralClient

team = EVTAgentTeam(
    pipeline=GraphEVTPipeline(EVTConfig(baseline_size=5_000)),
    client=MistralClient(model="mistral-small-latest"),
)
report = team.run("episode.csv", task="Найти вероятный первый контакт эпизода")
print(report.final_report)          # итог координатора
print(report.unverified_numbers)    # числа текста, которых нет в JSON-сводке
print(report.pipeline_verdict, report.agent_verdict, report.disagreement)
```

- Порядок ролей: вход → EVT → граф → локализация → координатор. Для n-D — пять
  вызовов API, для 1-D или без события — три (граф и локализация пропускаются).
- Агенты видят только ограниченную JSON-сводку, без сырых отсчётов;
  `report.result` (числа конвейера) они не меняют.
- Каждое число текста сверяется со сводкой (`verify_numbers`); при расхождении
  координатор один раз переписывает итог, остаток попадает в `unverified_numbers`.
- Координатор заканчивает JSON-вердиктом `{"event_detected": …, "source": …}`;
  он хранится рядом с вердиктом конвейера, `disagreement` показывает расхождение.
- Вместо Mistral подходит любой объект с методом `complete(system: str, user: str) -> str`.

**Ключ API.** Передавайте `MISTRAL_API_KEY` только через окружение или менеджер
секретов (`read -s MISTRAL_API_KEY; export MISTRAL_API_KEY`; в GitHub Actions —
`gh secret set MISTRAL_API_KEY` и `env: MISTRAL_API_KEY: ${{ secrets.MISTRAL_API_KEY }}`).
Не храните ключ в коде, данных, README, `.env.example` или Git; опубликованный
ключ отзовите. Библиотека не читает `.env` сама.

**HTTP 401/403** возникают до запуска агентов: проверьте, что в переменной
лежит значение действующего ключа (не имя секрета и не `replace_with_a_new_key`),
и перезапустите kernel. Клиент превращает их в `MistralAPIError` без ключа и
тела ответа. Ошибки соединения, `429` и `5xx` повторяются (`max_retries`, по
умолчанию 2).

### Корректный экспериментальный протокол

1. Разбивайте данные **по объектам и целым эпизодам** (пациент, двигатель,
   запись), а не по отсчётам — иначе качество завышено (см. [М8](#8-проверка--verification)).
2. Выбирайте фон, `top_k`, квантиль хвоста, `persistence` и метод графа только
   на обучающих данных; замораживайте их до единственного теста.
3. Проверяйте тренд, смену масштаба и качество аппроксимации хвоста
   (mean-residual-life, устойчивость параметров, QQ/PP).
4. Измеряйте частоту ложных тревог на заведомо нормальном участке, а не только
   по формуле.
5. Метрики: задержка детекции, ложные тревоги во времени, Top-1, Top-k, MRR,
   NLL, доверительные интервалы по независимым эпизодам.
6. Сравнивайте с базовыми моделями: самый ранний порог, самый большой пик, **без
   графа**, переставленный граф. GAT — только после этого.

### Ограничения

- Пропуски и бесконечности отклоняются; их обработка — часть заранее заданной
  предобработки.
- Порядок AR, масштабы DFA и полосы вейвлетов задаёт пользователь; выбирайте их
  на обучающих данных.
- Вероятности прозрачного ранжировщика не откалиброваны без отдельной
  валидационной выборки. Внимание GAT — не объяснение причинности.
- GNN/GAT полезны только при многих независимо размеченных эпизодах и проверке
  на отложенных записях.
- Медицинское или промышленное решение нельзя принимать только по выводу
  библиотеки.

---

## English

### What the library does

| Task | Code | Output |
|---|---|---|
| Input validation and coercion | `InputInspector`, `load_timeseries` | `[time, channel]` array, 1-D / n-D profile |
| "When": POT/GPD detection | `evt.detect`, `evt.find_events` | onset $\hat t$, threshold, indicator, all episodes of a recording |
| Graph hypothesis from the background | `GraphConfig`, `graph.build_graph` | dependence matrix $D$, edges, diagnostics |
| "Where": transparent ranking | `localization.rank_sources` | $P(s)$ over nodes and node features |
| Univariate series: graph of windows | `TemporalGraphConfig`, `build_temporal_graph` | windows as nodes, weighted edges, onset context |
| Univariate series: EVT with DFA and onset refinement (since 0.2.0) | `DFAOnsetConfig`, `detect_dfa`, `refine_onset` | alarm from a DFA indicator, a rule combining it with amplitude, refined onset $\hat t$ |
| Episode labelling | `EpisodeLabeler` | manual / pseudo / abstained |
| GNN and GAT training | `ProcessModelTrainer`, `GraphProcessModel` | NumPy models, learning curves, Top-1 / MRR / NLL |
| Batch evaluation | `EvaluationOrchestrator` | hit / miss / early_alarm / false_alarm, source ranks |
| Reviewer agents | `agents.EVTAgentTeam` | report, number check, verdict and disagreement |
| Synthetic ground truth | `graph_evt_agent.synthetic` | series with known $t^{*}$ and $s^{*}$ |
| Tools of the agent and the procedure (since 0.3.0) | `default_registry`, `ProcedureSpec`, `ProcedureAgent`, `SpecAdvisor` | plan, plan hash, call trace, evidence for reviewers |
| Three worked examples (since 0.3.0) | `presets`, `worked_examples`, `datasets` | checksum-verified data, numbers, comparison with `expected.json` |

The core depends only on `numpy` and `scipy`; Python ≥ 3.10.

### The procedure, the agent's tools and three worked examples (since 0.3.0)

Every method is a registered tool with a parameter schema. The agent (`ProcedureAgent`) executes a plan of tool calls
(`ProcedureSpec`). The plan is hashed before the data is read, and every call is recorded in a trace. An LLM may
**propose** a plan (`SpecAdvisor`) from the tool schema and the background only, but numbers come only from tools.

| Step | What it does | Tools |
|---|---|---|
| 0 | input, plan | `input.inspect`, `data.*` |
| 1 | indicators | `signal.bandpass`, `signal.ar_fit`/`ar_innovations`, `indicator.wavelet_energy`, `indicator.dfa`, `indicator.log_spectrum`, `indicator.rhythm_peak`, `indicator.kuramoto_order`, `indicator.mahalanobis`, `indicator.common_mode` |
| 2 | clean background | `background.artifact_mask` |
| 3 | scale | `scale.robust_z`, `scale.standard_z`, `scale.recent_past` |
| 4 | smooth, aggregate over nodes | `smooth.trailing_mean`, `aggregate.over_units` |
| 5 | EVT threshold | `threshold.gev_block`, `threshold.pot`, `threshold.sidak` |
| 6 | event rule | `events.any_above`, `events.runs`, `events.alarms`, `events.exceedances`, `events.rescue`, `events.decluster` |
| 7 | calibration | `calibration.run_probability`, `calibration.exceedance_curve` |
| 8 | where, per unit | `where.latency`, `where.thresholds`, `where.footprint`, `where.residual_z`, `where.agreement`, `where.sign_test` |
| 9 | where, on the graph | `graph.scalp`, `graph.groups`, `graph.build`, `where.cascade`, `where.rank_sources`, `model.gnn_gat`, `model.occlusion`, `graph.value` |

```python
from graph_evt_agent import ProcedureAgent, default_registry
from graph_evt_agent.presets import market_sp500

registry = default_registry()
registry.describe()                           # JSON schema of every tool, by step
agent = ProcedureAgent(market_sp500(n_days, episodes))
run = agent.run({"R": returns, "sectors": sectors})
run.outputs["extreme_days"], run.spec_hash, [c.as_dict() for c in run.trace]
```

Register your own tool with `registry.register(Tool("family.name", step, summary, fn, inputs, outputs, params))`.

**Three worked examples** ([`examples/`](examples), notebooks 07–09); each reproduces the numbers in its `expected.json`.

| Example | Event | Point | "When" indicator | Threshold | Result |
|---|---|---|---|---|---|
| [engine, C-MAPSS FD001](examples/engine_cmapss) | approach to failure | cycle | Mahalanobis distance (Ledoit–Wolf) | GEV on 3-cycle blocks, γ 0.99, 2 in a row; POT 0.8/0.999, 3 in a row | 100/100 and 99/100 engines; false alarms on healthy cycles 35 and 7 of 100 |
| [market, S&P 500](examples/market_sp500) | day of extreme loss | trading day | −mean return (common mode) | POT 0.9/0.998, r = 1 | 7 days against 1.5 expected |
| [brain, Siena PN13-3](examples/brain_siena) | seizure | second | 8 families per channel (DWT, rhythm, DFA) + Kuramoto R(t) per hemisphere | GEV blocks, γ 0.99 split by Šidák, 10 in a row | seizure hit at +9 s; all 37 events identical to the dissertation's detector |

**"When" and "where" on a graph.** A system is a graph. The nodes are channels, sensors or stocks; the edges are a
hypothesis about spread, built from the background only.
- "When" reads the whole graph over time, as one of:
  - the median over nodes;
  - the Mahalanobis distance (its precision matrix is a weighted partial-correlation graph);
  - the common mode;
  - the synchrony R(t) of a node group.
- "Where" reads single nodes at the event, from simplest to richest:
  1. graph-free per-node measures (latency, footprint, residual beyond the common mode);
  2. the cascade along the edges;
  3. transparent ranking with `rank_sources`;
  4. GNN/GAT, always paired with the empty graph (`graph.value`).
- Across the three examples:
  - "when" is solved in all three;
  - graph-free "where" is consistent in all three (ρ > 0 in 29 of 35 seizures, 99 of 100 engines, 4 of 4 episodes);
  - an independent label confirms "where" only for the engine (GNN 87 of 100 against 56 for the majority);
  - on scalp EEG the side of the focus is found at chance (10 of 22);
  - no edge hypothesis has yet beaten the empty graph.

Details: [`docs/PROCEDURE.md`](docs/PROCEDURE.md), §11.

**What the numbers do not say.**
- Rarity is not pathology.
- An edge is not a causal link.
- Agreement of two "where" measures shows a consistent answer, not a correct one.
- The first node to cross need not be the physical source.

### Installation

```bash
git clone https://github.com/D2718281828nis/Graph-EVT-agent.git
cd Graph-EVT-agent
python -m venv .venv && source .venv/bin/activate
python -m pip install -e .                    # core
python -m pip install -e '.[edf]'             # EDF/EDF+/BDF reader (pyEDFlib)
python -m pip install -e '.[viz,progress]'    # plots and progress bars
python -m pip install -e '.[llm]'             # Mistral client
python -m pip install -e '.[dev]'             # everything for development; then: pytest
```

### Using the package outside this repository

You do not need a clone to use the library from your own project: install
`graph-evt-agent` into any Python ≥ 3.10 environment straight from GitHub.

```bash
# current main
python -m pip install "graph-evt-agent @ git+https://github.com/D2718281828nis/Graph-EVT-agent.git@main"
# with extras (edf, viz, progress, llm, notebooks)
python -m pip install "graph-evt-agent[edf,viz] @ git+https://github.com/D2718281828nis/Graph-EVT-agent.git@main"
# reproducible: pin the 0.2.0 release commit
python -m pip install "graph-evt-agent @ git+https://github.com/D2718281828nis/Graph-EVT-agent.git@3f62dff0165e2fbfb8a9d9b9e8921ba610278b16"
```

As a dependency of your project:

```text
# requirements.txt
graph-evt-agent[edf] @ git+https://github.com/D2718281828nis/Graph-EVT-agent.git@3f62dff0165e2fbfb8a9d9b9e8921ba610278b16
```

```toml
# pyproject.toml
[project]
dependencies = [
  "graph-evt-agent[edf] @ git+https://github.com/D2718281828nis/Graph-EVT-agent.git@3f62dff0165e2fbfb8a9d9b9e8921ba610278b16",
]
```

```bash
uv add "graph-evt-agent @ git+https://github.com/D2718281828nis/Graph-EVT-agent.git"           # uv
poetry add "git+https://github.com/D2718281828nis/Graph-EVT-agent.git#3f62dff0165e2fbfb8a9d9b9e8921ba610278b16"  # Poetry
```

Without GitHub access (air-gapped machine, offline server), build a wheel where
you have a copy of the repository and move the file:

```bash
python -m pip wheel . --no-deps -w dist            # → dist/graph_evt_agent-0.3.0-py3-none-any.whl
python -m pip install dist/graph_evt_agent-0.3.0-py3-none-any.whl   # on the target machine
python -m pip install /path/to/Graph-EVT-agent     # or straight from a local folder
```

In Jupyter: `%pip install "graph-evt-agent[notebooks] @ git+https://github.com/D2718281828nis/Graph-EVT-agent.git"`,
then restart the kernel. Check the install with
`python -c "import importlib.metadata as m, graph_evt_agent; print(m.version('graph-evt-agent'))"` (prints `0.3.0`).

A minimal script in your project (CSV, EDF, a `[time, channel]` array or a `DataFrame`):

```python
from graph_evt_agent import (DFAOnsetConfig, EVTConfig, GraphConfig, GraphEVTPipeline,
                             load_timeseries)

data = load_timeseries("recording.csv")          # first baseline_size rows: clean background
pipeline = GraphEVTPipeline(
    EVTConfig(baseline_size=400, top_k=3, persistence=3),
    GraphConfig(method="partial", edge_rule="topk", top_k_edges=2),   # used on n-D
    onset=DFAOnsetConfig(),                                           # used on 1-D only
)
run = pipeline.run_detailed(data)

print(run.plan.route, run.plan.stop_reason)
if run.detection.detected:
    print("when (amplitude):", run.detection.time_index)
if run.ranking is not None:
    print("where:", run.input_profile.channel_names[run.ranking.source])
if run.onset is not None:
    print("onset (DFA):", run.onset.onset_time, run.onset.method)
```

Good to know:

* only the `graph_evt_agent` package is installed; `notebooks/`, `scripts/`,
  `tests/` and `docs/` stay in the repository and need a clone;
* the public API is the names in `graph_evt_agent.__all__` plus
  `graph_evt_agent.synthetic`; underscore-prefixed functions are internal and may
  change without notice;
* the core needs only `numpy` and `scipy`; `pyEDFlib`, `matplotlib`, `tqdm` and
  `mistralai` come with the `[edf]`, `[viz]`, `[progress]` and `[llm]` extras;
* pass the Mistral key through the `MISTRAL_API_KEY` environment variable or a
  secrets manager, not in code;
* PyPI rejects packages with direct-URL dependencies (`@ git+…`): if your own
  project is published on PyPI, make `graph-evt-agent` an optional dependency or
  ship the wheel alongside it.

### Quick start on synthetic data with a known answer

```python
from graph_evt_agent import EVTConfig, GraphConfig, GraphEVTPipeline
from graph_evt_agent.synthetic import make_propagation_episode

episode = make_propagation_episode(n_channels=6, source=2, seed=1)  # ring, burst in ch2 at t=420
pipeline = GraphEVTPipeline(
    EVTConfig(baseline_size=400, tail_quantile=0.95, alarm_probability=0.999,
              top_k=3, persistence=3),
    GraphConfig(method="partial", edge_rule="topk", top_k_edges=2),
)
run = pipeline.run_detailed(episode.as_input())
names = run.input_profile.channel_names
print("truth:", episode.event_time, names[episode.source])   # 420 ch2
print("when:", run.detection.time_index)                      # 420
print("where:", names[run.ranking.source])                    # ch2
print(run.plan.route, run.plan.stop_reason)                   # n-d None
```

With a single channel the same pipeline still finds the onset, but returns
`graph=None`, `ranking=None` and the stop reason `single_channel_cannot_localize`:
one sensor cannot identify the source (see [M2](#2-можно-ли-ответить-где--is-where-answerable)).

### Your own data

`load_timeseries` reads wide CSV (one row per time stamp, one column per channel,
a header row, a `timestamp`/`time`/`datetime`/`date_time` column or an explicit
`time_column=`) and EDF/EDF+/BDF (all signals at one sampling rate and length; no
hidden resampling). Arrays, `dict[str, sequence]`, pandas-like `DataFrame`s and
`TimeSeriesInput(values, timestamps, channel_names)` are accepted as well.
Missing values are an error by default (`InputConfig(missing="error" | "drop_rows" | "interpolate")`).
**The first `baseline_size` samples must be clean pre-event background**: the
normalisation, the EVT threshold and the graph are fitted on them only.

`pipeline.run_detailed(source)` returns a `PipelineResult` with `input_profile`,
`plan` (route, stationarity, completed actions, `stop_reason`), `detection`
(`time_index` $=\hat t$, `alarm_threshold`, `indicator`), `graph` (`adjacency`,
`dependence`, `method`, `diagnostics`), `ranking` (`node_ids`, `probabilities`,
`features`, `source`) and `process` (GNN/GAT output when a `process_model` is given).

### Choosing a graph hypothesis

The graph is a **hypothesis** about the paths along which an event can spread.
It is built from the background only and frozen before the event is analysed.
`method` ∈ `ar`, `dfa`, `kuramoto`, `ensemble`, `auto`, `corr`, `partial`,
`xcorr`, `pwxcorr`, `granger` selects the dependence measure; `edge_rule`
(`threshold` / `topk`), `surrogate_test`, `prune_indirect`, `max_lag`, `lag_step`
and `ridge` control the edges. The Russian table above summarises when each
measure fits; the formulas are in [M3](#3-гипотеза-графа--graph-hypothesis).
Prefer choosing the method on training data over `auto`.

### Univariate series: a graph of windows

For one channel the nodes are overlapping windows and "where" becomes "which
window contains the onset": `build_temporal_graph(series, TemporalGraphConfig(...))`
with `edge_method` ∈ `neighborhood`, `dfa`, `wavelet`, `ar`, pruning `prune` ∈
`none`, `threshold`, `knn`, `mst`, `disparity`, and optional onset-context
features `context=("ar", "wavelet", "dfa")`. Context looks
`max(context_horizons)` samples ahead, so it is retrospective.

### Univariate series: EVT with DFA (since 0.2.0, opt-in)

On one channel amplitude EVT has two blind spots: a **late onset** (the
persistence rule needs $r$ exceedances in a row, so the run start $\tau_r-r+1$
lags a slowly growing event, see [M1](#1-когда-potgpd-и-правило-устойчивости--when-potgpd-and-persistence)),
and **texture changes** (an event that changes the scaling, i.e. the Hurst
exponent, more than the amplitude is missed or caught late). `DFAOnsetConfig`
adds to the 1-D route a causal DFA indicator with its own POT/GPD threshold, a
rule combining it with the amplitude alarm, and onset refinement from the
before/after contrast of the DFA statistic. Formulas:
[M1b](#1b-dfa-на-одном-канале--dfa-on-one-channel).

```python
from graph_evt_agent import DFAOnsetConfig, EVTConfig, GraphEVTPipeline
from graph_evt_agent.synthetic import make_hurst_burst_episode

# a 2σ burst of fractional noise with H = 0.9 on a periodic background, t* = 440
episode = make_hurst_burst_episode(baseline_size=400, magnitude=2.0, delta_hurst=0.4,
                                   background="periodic", seed=42)
run = GraphEVTPipeline(EVTConfig(400, top_k=1, persistence=3),
                       onset=DFAOnsetConfig()).run_detailed(episode.values[:, 0])

print(run.plan.completed_actions)   # (..., 'detect_evt', 'detect_dfa', 'refine_onset')
print(run.detection.detected)       # False: amplitude EVT does not see the burst
print(run.onset.alarm_time, run.onset.decision_time)   # 506 508: DFA alarm
print(run.onset.onset_time, run.onset.method)          # 443 dfa: onset, t* = 440
```

`run.detection` is the unchanged amplitude result; the new output is
`run.onset` (`OnsetEstimate`): `alarm_time` (run start of the combined alarm),
`decision_time` ($\tau_r$), `onset_time` ($\hat t$), `accepted`, `method`
(`dfa`, `persistence_correction` or `no_alarm`), the `contrast` curve over
`search_times`, and `run.onset.detection` (`DFADetection`: both indicators, both
thresholds, `amplitude_time`, `dfa_time`, `alarm_probabilities`). "Detected" on
this route means the combined alarm of the chosen rule, so an event seen only by
DFA still ends in `single_channel_cannot_localize`, not `no_evt_detected`.

| `DFAOnsetConfig` field | Default | Meaning |
|---|---|---|
| `scales` | `(4, 8, 16)` | DFA box lengths $s$ inside the window |
| `window` | `64` | trailing window $w$, at least `4 * max(scales)` |
| `ar_order` | `8` | baseline AR whitening before DFA; `0` turns it off |
| `statistic` | `"fluctuation"` | $S_t$: mean $\log F(s)$; `"alpha"`: DFA slope; `"both"`: larger of the two $z$ |
| `rule` | `"either"` | `"amplitude"`, `"dfa"`, `"either"` (first of the two alarms, Šidák split), `"both"` (both within $w$ samples) |
| `tail_quantile`, `alarm_probability`, `persistence` | `0.95`, `0.999`, `3` | POT/GPD and persistence for $D_t$, as in `EVTConfig` |
| `lookback` | `128` | how far back from the alarm the onset is searched |
| `refine` | `True` | refine the onset after an alarm |
| `calibration` | `"bootstrap"` | threshold from independent windows bootstrapped from baseline AR innovations; `"baseline"`: from the overlapping baseline windows (comparison only) |
| `n_bootstrap`, `random_state` | `2000`, `0` | bootstrap size and seed (deterministic) |

The baseline must be at least `config.min_baseline()` = `ar_order + 2·window + 20`
samples (`ar_order + window + 19` with `refine=False`), i.e. 156 by default;
otherwise `GraphEVTPipeline` raises `ValueError`.

**Choosing a rule.** `"either"` when an event may show in amplitude or in
texture; `"dfa"` when only a change of scaling matters; `"both"` when few false
alarms matter more than sensitivity; `"amplitude"` with `refine=True` to keep the
old detector but get a closer onset. For pulses shorter than the window use
`refine=False` or `rule="amplitude"`: the contrast is flat and refinement drifts
early.

The building blocks work without the pipeline: `detect_dfa(x, evt, config)` →
`DFADetection`, `refine_onset(x, detection, evt, config)` → `OnsetEstimate`,
`rolling_dfa(x, baseline_size, config)` → `RollingDFA`, and the competitor
`energy_cusum_onset(x, baseline_size, alarm_time, decision_time)`. With `onset`,
`EvaluationOrchestrator` also reports the onset error (`onset_within_8`,
`onset_within_16`), alarm delay and per-rule detection / early / false-alarm
rates, and `EVTAgentTeam` gets an `onset` block in its evidence. Without `onset`
(the default) and on the n-D route the outputs are the same as in 0.1.0.
Walk-through: [`05_dfa_evt_1d.ipynb`](notebooks/05_dfa_evt_1d.ipynb); the full
benchmark with parameters tuned on separate seeds is
`python scripts/benchmark_dfa_onset.py` (writes `docs/benchmarks/dfa_onset.md`).

**Limits.** The indicator uses overlapping windows, so exceedances cluster and
the $\mathrm{ARL}_0$ formula does not hold: measure false alarms on a known-normal
stretch. At small scales $\log F(s)$ is close to a detrended variance, and a plain
energy CUSUM refines the onset as well as DFA does. Refinement uses up to $w-1$
samples after the alarm, so it is not online. The Šidák split assumes independent
indicators, but both see the same samples.

### Labelling, GNN/GAT training, evaluation

`EpisodeLabeler(pipeline).label(recordings, annotations=...)` finds every
declustered episode, ranks its source and labels it **manual** (matches an
expert annotation), **pseudo** (confident heuristic) or **abstained**.
`ProcessModelTrainer(GraphLearningConfig(...)).train(labels)` trains the GNN and
GAT with a split by recording and records loss/accuracy curves.
`EvaluationOrchestrator(pipeline).evaluate([EvaluationCase(...), ...])` scores
mixed 1-D and n-D cases. See the Russian code example above and
[`docs/STORY.md`](docs/STORY.md). Pseudo-labels only copy the heuristic ranker;
report quality on manual labels only.

### Reviewer agents

`EVTAgentTeam(pipeline, client).run(source, task=...)` runs the roles input →
EVT → graph → localisation → coordinator (five API calls for n-D, three for 1-D
or no event). Agents see a bounded JSON summary without raw samples and never
modify `report.result`. Every number in their text is checked against that
summary (`verify_numbers`); unverified numbers trigger one rewrite and are then
listed in `report.unverified_numbers`. The coordinator's JSON verdict is stored
next to the pipeline's verdict, with `report.disagreement`. Any object with
`complete(system: str, user: str) -> str` can replace `MistralClient`.
Pass `MISTRAL_API_KEY` through the environment or a secrets manager only; never
commit it. HTTP 401/403 means the key value is wrong or revoked.

### Experimental protocol and limits

Split by object and whole episode, not by sample; fix the baseline, `top_k`, tail
quantile, persistence and graph method on training data; check the tail fit;
measure false alarms on a known-normal stretch; compare against no-graph and
permuted-graph baselines before training a GAT. Missing values are rejected,
heuristic probabilities are uncalibrated, GAT attention is not a causal
explanation, and no medical or industrial decision should rest on this library
alone.

---

## Математика / Math

Раздел следует § 2.18 диссертации и файлу `methods_and_harness.md`
(репозиторий [dissertation-calculations](https://github.com/D2718281828nis/dissertation-calculations)).
Формулы приведены в том виде, в каком они реализованы в коде; ссылки — на модули
пакета.

This section follows § 2.18 of the dissertation and `methods_and_harness.md`.
Formulas are given as implemented; references point to package modules.

### 0. Постановка «когда — где» / The "when–where" problem

Система — граф взаимодействий $G=(V,E)$ с метрикой кратчайших путей $d(\cdot,\cdot)$.
Наблюдаются элементы $O\subseteq V$, $\lvert O\rvert=p$, ряд
$\mathbf X_t=(X_{t,o})_{o\in O}$, $t=1,\dots,T$. В момент $t^{*}$ в элементе
$s^{*}\in V$ зарождается экстремальное событие и распространяется по $G$. По
ряду, фону $\{1,\dots,T_b\}$, $T_b<t^{*}$, и гипотезе о графе требуется оценить

```math
\hat t\ \ (\text{«когда» / "when"}),\qquad P(\hat s=v),\ v\in V\ \ (\text{«где» / "where"}).
```

**RU.** Две задачи решаются последовательно и разными средствами: «когда» —
статистикой хвоста одного агрегированного индикатора, «где» — сравнением
откликов узлов на графе. Всё, что настраивается (нормировка, порог, граф),
оценивается только по фону $T_b$ — это защищает от утечки события в модель.

**EN.** The two questions are solved in sequence by different tools: "when" by
tail statistics of one aggregate indicator, "where" by comparing node responses
on a graph. Everything that is fitted (normalisation, threshold, graph) is fitted
on the background $T_b$ only, so the event cannot leak into the model.

| Символ / Symbol | Смысл / Meaning | В коде / Code |
|---|---|---|
| $p$, $T_b$ | число каналов; длина фона / channels; background length | `baseline_size` |
| $I_t$ | агрегированный индикатор / aggregate indicator | `detection.indicator` |
| $k$ | число самых отклонившихся каналов / top-k channels | `top_k` |
| $u,\ q$ | порог хвоста и его квантиль / tail threshold and its quantile | `tail_quantile` |
| $\gamma$, $q_{\mathrm{EVT}}$ | уровень непревышения; порог тревоги / non-exceedance level; alarm threshold | `alarm_probability`, `alarm_threshold` |
| $r$ | превышений подряд / exceedances in a row | `persistence` |
| $\pi_0,\ \pi_1$ | вероятность превышения до и после $t^{*}$ / exceedance probability before and after $t^{*}$ | — |
| $D$, $A$ | матрица зависимости; смежность / dependence; adjacency | `graph.dependence`, `graph.adjacency` |

### 1. «Когда»: POT/GPD и правило устойчивости / "When": POT/GPD and persistence

**Робастная стандартизация** по фону (`evt.detect`):

```math
z_{t,j}=\frac{\lvert X_{t,j}-m_j\rvert}{\max\!\big(1{,}4826\,\mathrm{MAD}_j,\ \varepsilon\big)},\qquad
m_j=\operatorname{med}_{t\le T_b}X_{t,j},\quad \mathrm{MAD}_j=\operatorname{med}_{t\le T_b}\lvert X_{t,j}-m_j\rvert .
```

**Индикатор Top-k** — среднее $k$ самых больших отклонений в момент $t$:

```math
I_t=\frac1k\sum_{j\in\mathcal T_k(t)} z_{t,j}.
```

**Порог POT/GPD.** $u$ — квантиль $q$ индикатора на фоне; к превышениям
$I_t-u>0$ на фоне подгоняется обобщённое распределение Парето
$\mathrm{GPD}(\hat\xi,\hat\sigma)$. Порог тревоги — квантиль уровня $\gamma$
безусловного распределения:

```math
q_{\mathrm{EVT}}=u+G^{-1}_{\hat\xi,\hat\sigma}\!\Big(\frac{\gamma-q}{1-q}\Big)
=u+\frac{\hat\sigma}{\hat\xi}\Big[\Big(\frac{1-\gamma}{1-q}\Big)^{-\hat\xi}-1\Big].
```

Если превышений на фоне меньше пяти, берётся эмпирический квантиль $\gamma$.

**Правило устойчивости.** $B_t=\mathbb 1[I_t>q_{\mathrm{EVT}}]$. Тревога — конец
$\tau_r$ первой после фона серии из $r$ превышений подряд; оценка начала
$\hat t=\tau_r-r+1$ (код возвращает начало серии).

**Утверждение 2.18.1 (М1).** Если $B_t$ независимы с вероятностью $\pi$, среднее
число наблюдений до первой серии из $r$ превышений

```math
\mu_r(\pi)=\sum_{j=1}^{r}\pi^{-j}=\frac{1-\pi^{r}}{(1-\pi)\,\pi^{r}} .
```

| Следствие / Corollary | Формула / Formula |
|---|---|
| Ложные тревоги, $\pi_0=1-\gamma$ / false alarms | $\mathrm{ARL}_0=\mu_r(1-\gamma)\ \geqslant\ (1-\gamma)^{-r}$ |
| Смещение оценки начала / onset bias | $\mathbb E[\hat t-t^{*}]=\mu_r(\pi_1)-r=\sum_{j=1}^{r}(\pi_1^{-j}-1)$ |
| Запаздывание тревоги / alarm delay | $\mathbb E[\tau_r-t^{*}]=\mu_r(\pi_1)-1$ |
| Кластеры превышений, экстремальный индекс $\theta$ / clustering | $\mathrm{ARL}_0\approx[\theta\,\pi_0\,P(L\geqslant r)]^{-1}$ |
| Короткий фон, $\hat\pi_0=\pi_0(1+\delta)$ / short background | $\ln\mathrm{ARL}_0(\hat\pi_0)\approx\ln\mathrm{ARL}_0(\pi_0)-r\ln(1+\delta)$ |

**RU.** Каждое лишнее превышение в правиле умножает среднее время без ложной
тревоги примерно в $1/(1-\gamma)$ раз: при $\gamma=0{,}999$ и $r=3$ это около
$10^9$ окон. Цена — смещение начала: при $\pi_1=0{,}5$ оно 1, 4 и 11 наблюдений
для $r=1,2,3$. Формула предполагает независимые превышения и точно известный
порог; короткий фон и кластеры превышений уменьшают $\mathrm{ARL}_0$, поэтому
частоту ложных тревог нужно дополнительно измерять на нормальном участке.

**EN.** Each extra required exceedance multiplies the mean time to a false alarm
by about $1/(1-\gamma)$: with $\gamma=0.999$, $r=3$ that is about $10^9$ windows.
The price is onset bias: 1, 4 and 11 samples for $r=1,2,3$ at $\pi_1=0.5$. The
bound assumes independent exceedances and an exact threshold; a short background
and clustering lower $\mathrm{ARL}_0$, so measure false alarms on a known-normal
stretch as well.

**Все эпизоды записи** (`evt.find_events`): после начала эпизода детектор ждёт
рефрактерный период $\rho$ и возврата $I_t\le q_{\mathrm{EVT}}$, поэтому одно
длинное отклонение — один эпизод. / After an onset the detector waits $\rho$
samples and for $I_t$ to fall below the frozen threshold, so one long excursion
is one episode.

### 1b. DFA на одном канале / DFA on one channel

`onset.rolling_dfa`, `onset.detect_dfa`, `onset.refine_onset` (по выбору /
opt-in: `GraphEVTPipeline(..., onset=DFAOnsetConfig())`). Все коэффициенты,
медианы и пороги оцениваются на фоне $t<T_b$ и замораживаются. / Every
coefficient, median and threshold is fitted on the background $t<T_b$ and frozen.

**Отбеливание / Whitening.** Коэффициенты AR($p$) $\varphi$ подгоняются по фону,
далее работают одношаговые инновации ($e_t=x_t$ при $p=0$):

```math
e_t=x_t-\varphi_0-\sum_{i=1}^{p}\varphi_i\,x_{t-i},\qquad t\ge p .
```

Без отбеливания гладкая сумма синусоид даёт $\alpha\approx2$ в каждом окне. /
Without it a smooth sum of sines drives DFA to $\alpha\approx2$ in every window.

**Скользящий DFA-1 (причинный) / Rolling DFA-1 (causal).** Для окна
$W_t=[t-w+1,\,t]$, $t\ge p+w-1$: профиль, остаток линейного тренда в $\lfloor w/s\rfloor$
непересекающихся блоках длины $s$, наклон и статистика:

```math
Y_k=\sum_{i=t-w+1}^{k}\big(e_i-\bar e_{W_t}\big),\qquad
F_t(s)=\Big(\frac{1}{s\lfloor w/s\rfloor}\sum_{b=1}^{\lfloor w/s\rfloor}\sum_{k\in b}\big(Y_k-\hat Y^{(b)}_k\big)^2\Big)^{1/2},
```

```math
\alpha_t=\frac{\sum_{s}(\ell_s-\bar\ell)\log F_t(s)}{\sum_{s}(\ell_s-\bar\ell)^2},\ \ \ell_s=\log s,\qquad
S_t=\frac{1}{\lvert\mathcal S\rvert}\sum_{s\in\mathcal S}\log F_t(s)\ \ (\texttt{"fluctuation"}) .
```

$S_t$ зависит только от $x_{\le t}$. / $S_t$ uses samples $\le t$ only.

**Индикатор / Indicator** по окнам, целиком лежащим в фоне, $B=\{t:\ p+w-1\le t<T_b\}$:

```math
D_t=\frac{\lvert S_t-\operatorname{med}_B S\rvert}{1{,}4826\,\mathrm{MAD}_B S}
\qquad(\texttt{"both"}:\ D_t=\max(D^{F}_t,D^{\alpha}_t)).
```

**Порог / Threshold.** $q_D$ — та же формула POT/GPD, что в § 1
(`evt.pot_threshold`), но подогнанная по $D$ для $N_{\mathrm{bs}}$ независимых
окон, собранных бутстрепом из инноваций фона. Перекрывающиеся окна фона сильно
автокоррелированы (в фоне 400 отсчётов лишь $\approx 400/w$ независимых окон), и
подгонка по ним занижает порог. / The same POT/GPD formula, fitted on $D$ of
$N_{\mathrm{bs}}$ independent windows bootstrapped from the baseline innovations;
the overlapping baseline windows are too autocorrelated for a 0.999 tail fit. DFA
alarm: first post-baseline run of $r$ values $D_t>q_D$.

**Правила / Rules**, $a$ и $d$ — начала серий амплитуды и DFA, решения в
$a+r_a-1$ и $d+r_d-1$:

```math
\texttt{either}:\ \tau=\min\big(a+r_a-1,\ d+r_d-1\big),\ \ \gamma_{\mathrm{each}}=\gamma^{1/2};\qquad
\texttt{both}:\ \lvert (a+r_a-1)-(d+r_d-1)\rvert\le w .
```

При независимых индикаторах `either` сохраняет вероятность «ни одного
превышения» равной $\gamma$ (поправка Шидака); индикаторы видят одни и те же
отсчёты, поэтому это приближение. / With independent indicators `either` keeps
the per-sample probability of no exceedance at $\gamma$; it is an approximation
because both see the same samples.

**Уточнение начала / Onset refinement.** Контраст статистики $w$ отсчётов после
$\tau$ и $w$ отсчётов до $\tau$, стандартизованный по контрастам фона:

```math
C(\tau)=S_{\tau+w-1}-S_{\tau-1},\qquad
\tilde C(\tau)=\frac{\lvert C(\tau)-\operatorname{med}_B C\rvert}{1{,}4826\,\mathrm{MAD}_B C},
```

```math
\hat t=\begin{cases}
\arg\max_{\tau\in\mathcal T}\tilde C(\tau), & \max_{\mathcal T}\tilde C>q_C,\\
\tau_r-r+1, & \text{иначе / otherwise},
\end{cases}\qquad
\mathcal T=\big[\max(T_b,\tau_r-L),\ \min(\tau_r-r+1,\ T-w)\big],
```

$q_C$ — порог POT/GPD по парам независимых бутстреп-окон, $L$ — `lookback`.
Уточнение использует до $w-1$ отсчётов после $\tau_r$. / $q_C$ is POT/GPD on
pairs of independent bootstrap windows; refinement uses up to $w-1$ samples after
$\tau_r$.

**Минимальный фон / Minimum background:** $T_b\ge p+2w+20$ (с уточнением /
with refinement) или $p+w+19$ (без / without).

**Конкурент / Competitor** (`energy_cusum_onset`): CUSUM Пейджа по энергии
инноваций, начало — отсчёт после последнего обнуления $G_t$ / Page's CUSUM on
innovation energy, onset after the last reset:

```math
y_t=\frac{e_t^2}{\hat\sigma^2_B}-(1+k),\qquad G_t=\max(0,\ G_{t-1}+y_t) .
```

**RU.** На малых масштабах $\log F(s)$ близок к логарифму дисперсии после
удаления тренда, поэтому DFA-индикатор во многом реагирует на энергию; сравнение с
этим конкурентом показывает, что добавляет именно показатель масштабирования.
**EN.** At small scales $\log F(s)$ is close to a log detrended variance, so the
DFA indicator largely tracks energy; the competitor shows what the scaling
exponent itself adds.

### 2. Можно ли ответить «где»? / Is "where" answerable?

**Определение 2.18.2.** $O$ **дважды разрешает** $V$, если для любых $u\neq v$
найдутся $o_1,o_2\in O$ с $d(u,o_1)-d(u,o_2)\neq d(v,o_1)-d(v,o_2)$.

**Теорема 2.18.1 (М2).** Пусть моменты прихода $a_o=t^{*}+d(s^{*},o)/c$ при
неизвестных $t^{*}$ и $s^{*}$. Источник однозначно восстанавливается по
$(a_o)_{o\in O}$ при любом $s^{*}$ тогда и только тогда, когда $O$ дважды
разрешает $V$.

| Следствие / Corollary | Вывод / Conclusion | В коде / Code |
|---|---|---|
| $p=1$ | источник неидентифицируем; «где» становится временны́м — окно начала / source is not identifiable; "where" becomes the onset window | `stop_reason="single_channel_cannot_localize"`; граф окон `build_temporal_graph` |
| $O=V$ | идентифицируем; ошибки дают шум, затухание и смещение тревоги / identifiable; errors come from noise, decay, alarm bias | n-D маршрут / route |
| $s^{*}\notin O$ | самый ранний наблюдаемый — ближайший к источнику, а не источник / earliest observed node is the nearest, not the source | — |

**Утверждение 2.18.3 (шум).** При $a_o=t^{*}+d(s^{*},o)/c+\varepsilon_o$,
$\varepsilon_o\sim\mathcal N(0,\sigma^2)$ и центрировании $P=I-\tfrac1p\mathbf 1\mathbf 1^{\top}$
(неизвестное $t^{*}$ уходит):

```math
\hat s=\arg\min_{v}\big\lVert P(\mathbf a-\mathbf d_v/c)\big\rVert^2,\qquad
P\big(\mathrm{RSS}(v)<\mathrm{RSS}(u)\big)=\Phi\!\left(-\frac{\lVert P(\mathbf d_u-\mathbf d_v)\rVert}{2c\sigma}\right).
```

**RU.** Две гипотезы-источника тем легче спутать, чем меньше различаются их
центрированные профили расстояний до датчиков: соседи по кольцу — типичная
ошибка. **EN.** Two candidate sources are confused more often the closer their
centred distance profiles are; ring neighbours are the typical error.

**Утверждение 2.18.4 ($p=1$, уровень случайности).** Для окон длины $w$ с шагом
$h$ и $N_w$ окон момент начала лежит в $\lceil w/h\rceil$ окнах, поэтому

```math
\pi_{\mathrm{rnd}}\approx\frac{\lceil w/h\rceil}{N_w},\qquad
\#\text{попаданий в } n \text{ записях}\ \sim\ \mathrm{Bin}(n,\pi_{\mathrm{rnd}})\ \text{при нулевой гипотезе / under } H_0 .
```

### 3. Гипотеза графа / Graph hypothesis

Рёбра строятся по матрице зависимости $D$, вычисленной **только на фоне**
$\mathbf X_{1:T_b}$ (`graph.build_graph`). Правило рёбер по умолчанию —
$A_{ij}=\mathbb 1[D_{ij}\ge\theta]$, симметризованное, с петлями $A_{ii}=1$.

| `method` | $D_{ij}$ |
|---|---|
| `ar` | $\lvert\operatorname{corr}(\varepsilon^{\mathrm{AR}}_i,\varepsilon^{\mathrm{AR}}_j)\rvert$, $\varepsilon^{\mathrm{AR}}$ — остатки AR(`ar_order`) каждого канала |
| `dfa` | $\tfrac12\,\overline{\lvert\operatorname{corr}(\varepsilon_i^{(n)},\varepsilon_j^{(n)})\rvert}^{\,n}+\tfrac12\,e^{-\lvert\alpha_i-\alpha_j\rvert}$ |
| `kuramoto` | $\Big\lvert\dfrac{1}{ST}\sum_{s}\sum_t e^{i(\phi_i(t,s)-\phi_j(t,s))}\Big\rvert$ (PLV), ребро только при $D_{ij}>$ квантиля суррогатов |
| `ensemble` | $\sqrt{D^{\mathrm{DFA}}_{ij}D^{\mathrm{K}}_{ij}}$; рёбра — пересечение $A^{\mathrm{DFA}}\wedge A^{\mathrm K}$ |
| `corr` | $\lvert\operatorname{corr}(x_i,x_j)\rvert$ |
| `partial` | $\lvert -P_{ij}/\sqrt{P_{ii}P_{jj}}\rvert$, $P=\operatorname{pinv}(\operatorname{corr}\mathbf X)$ |
| `xcorr` | $\max_{\lvert\ell\rvert\le L}\operatorname{corr}\big(x_i(t),x_j(t+\ell)\big)$, лаг пары — в `diagnostics["lag"]` |
| `pwxcorr` | то же на AR-инновациях (выбеливание Бокса — Дженкинса) |
| `granger` | $\max(G_{ij},G_{ji})$, $G_{im}=\ln\big(J_m^{(-i)}/J_m\big)$ |

**DFA** (`dfa`). Профиль $Y_j(t)=\sum_{\tau\le t}(x_j(\tau)-\bar x_j)$ режется на
окна масштаба $n$, в каждом удаляется линейный тренд, остаток $\varepsilon_j^{(n)}$:

```math
F_j(n)=\sqrt{\overline{\big(\varepsilon_j^{(n)}\big)^2}}\ \propto\ n^{\alpha_j}.
```

Ребро сочетает детрендированную взаимную корреляцию (по всем масштабам) и
близость показателей $\alpha$: оба канала одинаково «помнят» прошлое.

**Вейвлет–Курамото** (`kuramoto`). Фаза $\phi_j(t,s)=\arg W_j(t,s)$, где
$W_j(t,s)=\sum_\tau x_j(\tau)\,\psi_s^{*}(\tau-t)$, $\psi_s(\tau)=e^{2\pi i\tau/s}e^{-\tau^2/(2s^2)}$
(вейвлет Морле на периодах `wavelet_periods`). Значимость — 99 (по умолчанию)
суррогатов с независимым циклическим сдвигом фаз каждого канала; ребро, если
$D_{ij}\ge\theta$ и $D_{ij}$ выше квантиля `surrogate_quantile` суррогатов.
Диагностика — параметр порядка Курамото
$R_s=\overline{\big\lvert\tfrac1N\sum_j e^{i\phi_j(t,s)}\big\rvert}^{\,t}$.

**Условная причинность по Грейнджеру** (`granger`). Цель $m$ регрессируется (ridge)
на лаги $\ell\in\{\Delta,2\Delta,\dots,L\}$ **всех** каналов; $J_m$ — остаточная
сумма квадратов, $J_m^{(-i)}$ — то же без блока лагов канала $i$. Двухшаговый путь
$i\to j\to m$ объясняется прошлым $j$ и ребра $i-m$ не даёт — в отличие от
попарных мер.

**Правила рёбер / Edge rules.**

| Правило / Rule | Формула / Formula |
|---|---|
| `threshold` | $A_{ij}=\mathbb 1[D_{ij}\ge\theta]$ |
| `topk` | $A_{ij}=1$, если $j$ среди $k$ сильнейших партнёров $i$ или наоборот / if $j$ is among the $k$ strongest partners of $i$ or vice versa |
| `surrogate_test` | $A_{ij}\leftarrow A_{ij}\wedge \mathbb 1\big[D_{ij}>Q_{q}\{D_{ij}^{(b)}\}_{b=1}^{B}\big]$, $D^{(b)}$ — после циклических сдвигов каналов |
| `prune_indirect` | убрать $i-j$, если есть $k$: $D_{ik},D_{kj}>D_{ij}$ и $\big\lvert\,\lvert\ell_{ik}\rvert+\lvert\ell_{kj}\rvert-\lvert\ell_{ij}\rvert\,\big\rvert\le$ `lag_tolerance` |

**RU.** Граф — проверяемая гипотеза, а не факт: корреляция может соединить
каналы через общую внешнюю причину или двухшаговый путь, поэтому есть условные
меры (`partial`, `granger`) и суррогатный тест. Выбирайте меру до теста.
**EN.** The graph is a testable hypothesis, not a fact: correlation can link
channels through a common driver or a two-step path, hence the conditional
measures (`partial`, `granger`) and the surrogate test. Choose the measure before
testing.

### 4. «Где»: прозрачное ранжирование / "Where": transparent ranking

В окне отклика $[\hat t,\hat t+w)$, $w=12$ (`localization.rank_sources`),
для каждого узла $j$:

```math
\text{peak}_j=\max_t z_{t,j},\qquad
E_j=\overline{z_{t,j}^2},\qquad
\text{lat}_j=\min\{t-\hat t:\ z_{t,j}\ge\max(3,\tfrac12\text{peak}_j)\},
```

```math
\deg_j=\sum_i A_{ji}-1,\qquad
\text{nbr}_j=\frac{(A\,\text{peak})_j}{\sum_i A_{ji}},\qquad
P(s=j)=\operatorname{softmax}_j\!\big(\text{peak}_j+\sqrt{E_j}+0{,}15\,\text{nbr}_j-0{,}5\,\text{lat}_j\big).
```

$\hat s=\arg\max_j P(s=j)$.

**RU.** Источник — узел, который ответил **раньше и сильнее**, и чьи соседи по
графу тоже ответили. Веса фиксированы и не обучаются, поэтому ранжирование
прозрачно и служит базовой моделью для GNN/GAT; его вероятности не
откалиброваны. **EN.** The source is the node that responded **earlier and
stronger** and whose graph neighbours also responded. The weights are fixed, not
learned, so the ranking is transparent and is the baseline for GNN/GAT; its
probabilities are not calibrated.

### 5. Обучаемые GNN и GAT / Learned GNN and GAT

`learning.GraphProcessModel` — классификатор узла-источника на NumPy. Признаки
$X$ стандартизуются по обучающим эпизодам; $\tilde A$ — веса рёбер с петлями,
$\hat P=D^{-1}\tilde A$ — построчная нормировка.

```math
\text{GNN:}\quad H=\tanh\!\big([X\ \Vert\ \hat PX\ \Vert\ \hat P^{2}X]\,W+b\big),\qquad
\text{logit}_j=H_j\,v+c .
```

```math
\text{GAT:}\quad e_{ij}=\mathrm{LeakyReLU}_{0.2}\!\big(a_1^{\top}x_i+a_2^{\top}x_j\big)+\log\tilde A_{ij},\qquad
\alpha_{ij}=\operatorname{softmax}_{j:\tilde A_{ij}>0}e_{ij},\qquad
H=\tanh\!\big([X\ \Vert\ \alpha X]\,W+b\big).
```

Обе модели: $P(s=j)=\operatorname{softmax}_j(\text{logit}_j)$, функция потерь —
перекрёстная энтропия $-\log P(s^{*})$ с L2, оптимизатор Adam. Матрица $\alpha$ —
граф процесса конкретного эпизода; на взвешенном графе $\log\tilde A_{ij}$
работает как априорный вес.

**Утверждение 2.18.7 (вклад рёбер).** При $A=\varnothing$ ($\tilde A=I$) слой GNN
вырождается в $\sigma(XW)$, а GAT с $\mathcal N(i)=\{i\}$ даёт $\alpha_{ii}=1$.
Поэтому разность $\Delta_G=M(f_\theta(X,A))-M(f_\theta(X,\varnothing))$ изолирует
вклад рёбер. **EN.** With an empty graph both layers reduce to a per-node MLP, so
$\Delta_G$ isolates what the edges add; always report it.

### 6. Один канал: граф окон / One channel: a graph of windows

`temporal.build_temporal_graph`: узлы — окна длины $w$ с шагом $h$, признаки —
те же пять, что в § 4. Веса рёбер:

| `edge_method` | $w_{ab}$ |
|---|---|
| `neighborhood` | $\mathbb 1[\lvert a-b\rvert\le n_{\mathrm{nb}}]$, $n_{\mathrm{nb}}=$ `neighborhood` |
| `dfa` | кросс-DFA, окна в роли каналов / windows play the role of channels |
| `wavelet` | $\big(1-\sqrt{\mathrm{JSD}(p_a,p_b)}\big)\sqrt{E_{\min}/E_{\max}}$, $p$ — доли энергии уровней ДВП |
| `ar` | $\lvert\operatorname{corr}\rvert$ инноваций AR, подогнанной по фону |

Прореживание сохраняет веса: порог; $k$ сильнейших; максимальное остовное
дерево ∪ $k$ сильнейших (граф связен); фильтр несоразмерности (Serrano и др.,
2009) — ребро остаётся при

```math
p_{ab}=\Big(1-\frac{w_{ab}}{s_a}\Big)^{k_a-1}<\alpha,\qquad s_a=\sum_b w_{ab},\ k_a=\deg a .
```

**Контекст начала события** (`context`): начало события — точка разладки, поэтому
к окну $[t,t+H)$ добавляется его уровень относительно фона и контраст с
$[t-H,t)$ для $H\in$ `context_horizons`: энергия AR-инноваций
$\log\overline{\varepsilon^2}_{[t,t+H)}$, расстояние Йенсена — Шеннона
вейвлет-спектра до спектра фона, сдвиг показателя DFA. На синтетике с контекстом
`ar` центр найденного окна попадает в ±16 отсчётов от начала в 100 % записей, без
него — около 25 %.

### 7. Разметка эпизодов / Episode labelling

`labeling.EpisodeLabeler`: для каждого начала $t_k$ из `find_events`

```math
\text{origin}(t_k)=\begin{cases}
\text{manual}, & \lvert t_k-t_{\mathrm{ann}}\rvert\le\tau_{\mathrm{match}},\\
\text{pseudo}, & P_{(1)}\ge c_{\min}\ \text{и}\ P_{(1)}-P_{(2)}\ge\delta_{\min},\\
\text{abstained}, & \text{иначе / otherwise},
\end{cases}
```

где $P_{(1)}\ge P_{(2)}$ — две наибольшие вероятности ранжировщика; по умолчанию
$c_{\min}=0{,}5$, $\delta_{\min}=0{,}2$, $\rho=50$, $\tau_{\mathrm{match}}=25$.

**RU.** Модель, обученная только на псевдометках учителя $T$, в пределе
воспроизводит $T$, т. е. её точность равна точности $T$. Псевдометки годятся для
предобучения; качество — только по ручной разметке, разбиение — по записям.
**EN.** A model trained only on a teacher's pseudo-labels at best reproduces the
teacher. Use them for pre-training; measure quality on manual labels only, with a
split by recording.

### 8. Проверка / Verification

**Метрики локализации** (`training.ranking_metrics`), $\mathrm{rank}$ — место
истинного источника:

```math
\mathrm{Top}\text{-}1=\overline{\mathbb 1[\mathrm{rank}=1]},\quad
\mathrm{Top}\text{-}k=\overline{\mathbb 1[\mathrm{rank}\le k]},\quad
\mathrm{MRR}=\overline{1/\mathrm{rank}},\quad
\mathrm{NLL}=-\overline{\log P(s^{*})} .
```

**Исходы детекции** (`EvaluationOrchestrator`): hit (с задержкой $\hat t-t^{*}$),
early_alarm ($\hat t<t^{*}$), miss, false_alarm, correct_rejection.

**Завышение при случайном разбиении (М3, утв. 2.18.5–2.18.6).** Узлы одной группы
(ствол, двигатель, сектор, запись) размера $m$ имеют согласованные метки. При
случайном $K$-кратном разбиении хотя бы один сосед тестового узла оказывается в
обучении с вероятностью $1-K^{-(m-1)}$, и

```math
\mathbb E\,\hat R_{\mathrm{grp}}=R_{\mathrm{new}},\qquad
\Delta=\big(1-K^{-(m-1)}\big)(h-a_0),
```

где $h$ — согласие меток на рёбрах, $a_0$ — честное качество на новых группах.
**EN.** A random split leaks group neighbours into training and inflates the
metric by $\Delta$; split by group.

**Ценность графа (М4, опр. 2.18.3).** Граф полезен при группированном разбиении,
только если одновременно (а) $\bar\Delta_G>0$; (б) $\Delta_G>0$ на каждой
затравке; (в) односторонний $p<0{,}05$ по критерию Надо — Бенжио на фолдах:

```math
t=\frac{\bar d}{\sqrt{\left(\frac1J+\frac{n_{\mathrm{test}}}{n_{\mathrm{train}}}\right)s_d^2}},\qquad
d=M(G)-M(\varnothing),\qquad \mathrm{df}=J-1 .
```

Полная реализация правила — в `dissertation-calculations` (`graph_hypotheses.decision`);
здесь для этого служат `GraphProcessModel` с единичной матрицей смежности и
`ranking_metrics`.

**Структура графа.** Различие двух гипотез — индекс Жаккара
$J(E_1,E_2)=\lvert E_1\cap E_2\rvert/\lvert E_1\cup E_2\rvert$; восстановление
физических групп — $w(E)=\overline{\mathbb 1[g_i=g_j]}_{(i,j)\in E}$ против
случайного уровня $w_{\mathrm{rnd}}=\sum_g n_g(n_g-1)/\big(n(n-1)\big)$.

**RU.** Восстановление структуры и предсказательная ценность графа — разные
свойства, проверяйте и сообщайте их раздельно. **EN.** Recovering structure and
adding predictive value are different properties; test and report them
separately.

### 9. Числовая верность агентов / Numerical fidelity of agents

Конвейер выдаёт $y=f_\theta(X)$; агентный слой пишет текст $A=L(s(y))$ по
ограниченной сводке $s(y)$. $y$ вычисляется до $L$ и не является входом ни
одного численного шага, поэтому $f_\theta(X)$ не зависит от $L$ (проверено
тестом с подставным клиентом). Ответ принимается, если

```math
\forall a\in N(A)\ \ \exists e\in N(s(y)):\quad \lvert a-e\rvert\le\tfrac12\,10^{-d(a)}\ \ \text{или}\ \ \lvert a-100e\rvert\le\tfrac12\,10^{-d(a)},
```

где $N(\cdot)$ — числа текста, $d(a)$ — число знаков после запятой; целые меньше
10 не проверяются (`agents.verify_numbers`).
**EN.** Every number in the agents' text must equal a summary value rounded to
the written precision (or its percentage); otherwise the answer is rewritten once
and the remaining mismatches are flagged.

### 10. Что известно на проверке / What the checks show

| Проверка / Check | Результат / Result |
|---|---|
| Синтетика выше: кольцо 6 каналов, источник `ch2`, начало 420 / synthetic ring above | $\hat t=420$, $\hat s=$ `ch2` |
| Сеть с задержанными связями, `granger` / delayed-link network | рёбра восстановлены точно на 3 затравках; слабейшая истинная пара сильнее сильнейшей ложной более чем в 5 раз |
| Гауссова цепочка, `partial` против `corr` / Gaussian chain | `partial` находит ровно цепочку; `corr` соединяет все пары |
| Независимый шум, `surrogate_test` / independent noise | не больше 2 ложных рёбер из 10 пар |
| Обратная совместимость построителей / builder backward compatibility | 72 из 72 сравнений побитово равны |
| $p=1$, контекст `ar` / onset context | окно начала: 100 % с контекстом, ≈ 25 % без него |
| $p=1$, DFA: всплеск Хёрста 2σ, $\Delta H=0{,}4$, периодический фон, 40 затравок / Hurst burst | обнаружение: амплитуда 40 %, `either` 95 %; $\lvert\hat t-t^{*}\rvert\le16$: 10 % у начала серии, 70 % у `either` + уточнение (медиана 52,5 → 8,5 отсчёта) |
| $p=1$, DFA: всплеск дисперсии 2σ, $\Delta H=0$, белый шум, 40 затравок / variance burst | обнаружение 42 % → 100 % (`either`); в пределах ±16: 3 % → 95 %; там, где есть амплитудная тревога, CUSUM по энергии не хуже DFA-уточнения (медиана 2 против 3) |
| $p=1$, DFA: слабый всплеск 0,5σ / weak burst | не находит ни один метод (DFA — 15 % затравок, ошибка ≈ 100 отсчётов) |
| $p=1$, DFA: короткий импульс 8σ, 25 отсчётов, AR(1) / short pulse | амплитуда точна (медиана 0); DFA-уточнение уводит начало раньше (медиана 11) — `refine=False` |
| $p=1$, DFA без события: 100 рядов белого шума × 1000 отсчётов, $\gamma=0{,}999$ / event-free | доля превышений $D_t$: 0,25 % с `calibration="bootstrap"`, 3,1 % с `"baseline"` (номинал 0,1 %); ряды с ложной тревогой DFA: 8 из 100 против 48 из 100 |
| Обратная совместимость 0.2.0: `onset=None` и маршрут n-D / 0.2.0 backward compatibility | 134 сохранённых массива v0.1.0 сравниваются побитово (`tests/test_onset.py`); побитовое равенство зависит от сборки numpy/scipy |
| Три реальные системы (стерео-ЭЭГ, C-MAPSS, S&P 500), расчёт в `dissertation-calculations` / three real systems | графы хорошо восстанавливают физические группы (фазовая синхронность — 77 % рёбер внутри электродного ствола при 7,7 % у случайного графа), но ценность графа для ГНС по правилу (а)–(в) не подтверждена ни в одной из 34 проверок |

Строки DFA посчитаны кодом раздела 6 ноутбука 05 (затравки 0–39,
`EVTConfig(400, top_k=1, persistence=3)`, `DFAOnsetConfig()` по умолчанию; детекция —
тревога не раньше $t^{*}$). / The DFA rows come from section 6 of notebook 05
(seeds 0–39, default settings; detection means an alarm at or after $t^{*}$).

**RU.** Практический вывод: граф полезен как проверяемая модель структуры,
для локализации и интерпретации; заявлять, что он повышает точность ГНС, можно
только после правила (а)–(в) при группированном разбиении.
**EN.** In practice the graph is useful as a testable model of structure, for
localisation and interpretation; claim that it improves GNN accuracy only after
the (a)–(c) rule under a grouped split.

---

### 11. Процедура и граф / The procedure and the graph

Десять шагов, формулы каждого инструмента и разбор «когда и где на графе» — в
[`docs/PROCEDURE.md`](docs/PROCEDURE.md). The ten steps, the formula behind each tool and the graph approach to
"when" and "where" are in [`docs/PROCEDURE.md`](docs/PROCEDURE.md).

## Лицензия / License

См. / See [LICENSE](LICENSE).
