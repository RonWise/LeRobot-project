# Запуск SO-101

[Данные](#inputs) · [Симуляция](#sim) · [Сбор](#collect) · [Обучение](#train) · [Робот](#robot)

Все команды выполняйте из корня проекта. Команда `make help` показывает доступные цели. Параметры GPU и видеокодека задаются в `.env`. Скопируйте [env.example](../env.example) при первой установке. Если NVENC недоступен, задайте `SO101_VIDEO_ENCODER=cpu`.

<a id="inputs"></a>
## 1. Веса и данные

Для инференса нужны каталог выбранного чекпоинта и общая VLM. При наличии локального проекта с результатами или комплекта `so101-inference` подключите его одной командой. Укажите свой путь к корню комплекта.

```bash
make link SOURCE="/path/to/so101-inference"
```

Команда создаёт символьные ссылки на хосте и файл `docker/compose.links.yaml` для подключения тех же файлов к Docker в режиме чтения. Файл формируется локально. Если ссылки уже настроены, этот шаг можно пропустить. После изменения ссылок выполните `make up`. Внешний диск должен оставаться подключённым, пока ссылки указывают на него.

| Что подключить | Путь в проекте |
|---|---|
| Общая VLM с токенизатором | `models/vlm/` |
| Прогрев модели на роботе | `data/expert.npz` |
| S, шаг 090000 | `models/S_dense500_90k/pretrained_model/` |
| R, шаг 030000 | `models/R_planner_30k/pretrained_model/` |
| SR, шаг 030000 этапа REAL | `models/SR_dense500_90k_planner/pretrained_model/` |
| Исходная SmolVLA для обучения S и R | `models/base/` |
| SIM S569 | `data/sim/` с `lerobot/`, `lerobot.diagnostics/`, `coverage.csv`, `summary.json` |
| REAL MPlib | `data/planner/` с `real/`, `real.diagnostics/`, `pairs.json` |

При ручном переносе копируйте весь `pretrained_model/` с процессорами и соседний `training_state/so101_resume.json` с контрольными суммами. В исходном комплекте они находятся в `outputs/training/<MODEL>/checkpoints/<шаг>/`. Комплект для инференса не содержит обучающих датасетов и исходной модели. Для подключения всех входов из одного источника вместо комплекта можно вызвать `make link SOURCE=/path/to/so101-course` с локальным проектом, содержащим эти входы. При конфликте существующих путей команда остановится.

<a id="sim"></a>
## 2. SIM и оценка успешности

```bash
make build
make up
make ps
```

Выберите одну из двух сцен. Имена трёх моделей и значения по умолчанию заданы в [inference.yaml](../configs/inference.yaml). K можно менять от 1 до 50. Для запуска без окна добавьте `--headless` в `ARGS`.

```bash
make inference MODEL=S_dense500_90k CONFIG=configs/scenes/s569_demo.yaml K=40 ARGS="--relaxed"
make inference MODEL=R_planner_30k CONFIG=configs/scenes/lelab_demo.yaml K=20
make inference MODEL=SR_dense500_90k_planner CONFIG=configs/scenes/s569.yaml KEY=episode_000148 K=30
```

В `s569_demo.yaml` оставлена раскладка `episode_000148`. Для оценки на всех 57 раскладках используется полный [s569.yaml](../configs/scenes/s569.yaml). Пример одного замера с четырьмя батчами и одной загрузкой модели.

```bash
make sr MODEL=S_dense500_90k K=40 MAX_STEPS=1000 SR_BATCH_SIZE=16 ARGS="--relaxed"
```

Для повторения таблицы в README меняйте `MODEL` и K между 20, 30 и 40. Сводка сохраняется в `outputs/sr/<запуск>/summary.json`. Для остановки контейнеров используйте `make down`.

<a id="collect"></a>
## 3. MPlib и сбор демонстраций в SIM

Одиночный план с окном или без него и проверка манифеста без запуска эпизодов.

```bash
make planner CONFIG=configs/scenes/s569.yaml
make planner-headless CONFIG=configs/scenes/lelab_demo.yaml
make collect CONFIG=configs/scenes/s569.yaml ARGS="--dry_run --output_dir outputs/plan_s569"
```

Сбор использует [манифесты размещений](../configs/collections/) в координатах основания робота. В LeLab одна раскладка, в S569 — 500. Для каждого запуска указывайте новый каталог. Для полного S569 предусмотрите около 185 ГиБ и запас под временные файлы.

```bash
make collect CONFIG=configs/scenes/lelab_demo.yaml NUM_ENVS=1 WORKERS=1 ARGS="--output_dir outputs/lelab"
make collect CONFIG=configs/scenes/s569.yaml NUM_ENVS=8 WORKERS=4 ARGS="--output_dir outputs/s569_dense_run"
```

Успешные эпизоды экспортируются в `lerobot/`. Сохраните также `lerobot.diagnostics/`, `summary.json` и `coverage.csv`. Для подключения нового сбора к обучению укажите его файлы в `data/sim/`. Проверка разбиения ожидает исходные 498 успешных случаев, включая 50 фиксированных для валидации. При другом составе потребуется пересмотреть разбиение.

<a id="train"></a>
## 4. Обучение

[Три конфигурации](../configs/train/) используют AdamW, постоянный LR `3e-4`, батч 16 и сохранение каждые 1 000 шагов. `make check` проверяет входы. Следующая команда запускает обучение только при успешной проверке.

```bash
make check MODEL=S_dense500_90k && make train MODEL=S_dense500_90k
make check MODEL=R_planner_30k && make train MODEL=R_planner_30k
make check MODEL=SR_dense500_90k_planner && make train MODEL=SR_dense500_90k_planner
```

S обучается от базовых весов за один запуск в 90 000 шагов. В исходном эксперименте после 30 000 шагов обучение продолжили с состоянием AdamW. R стартует с базовых весов, SR — с проверенного чекпоинта S из `models/S_dense500_90k/`. Для повторного обучения SR с другой версией S сверяйте путь, контракт и SHA-256 исходных весов в конфиге SR.

Новые запуски пишутся в `outputs/training/<MODEL>/`. После прерывания при наличии сохранённого состояния используйте `make train MODEL=R_planner_30k ARGS="--resume latest"` с именем своего запуска. Подключённые веса в `models/` остаются прежними.

<a id="robot"></a>
## 5. Стенд SO-101

На ноутбуке нужны Python 3.12 с venv и Tk, FFmpeg, v4l-utils, доступ к USB и рабочий Docker для симулятора. Приводы и камеры обслуживает `.venv` на хосте. Сохраните квалифицированную сессию своего стенда в `outputs/lab/day02_lelab/` или задайте `SESSION=путь` для каждой команды. Нужны конфигурация устройств, калибровка привода, эталон камер, `qualification.json` и относящиеся к нему файлы проверок. Профиль рассчитан на конкретный стенд. При смене оборудования требуется повторный допуск. Файл `configs/robot/models.json` входит в проверенный профиль HOME и связан с калибровкой по SHA-256. Выбор весов для SIM и робота выполняется только через `configs/inference.yaml`.

```bash
make robot-setup
make preflight
make up
make calibrate-scene
make pick-preview
make vla-preview MODEL=S_dense500_90k K=40
```

`robot-setup` создаёт окружение один раз. `preflight` сверяет файлы без обращения к приводам. При калибровке разместите кубик и площадку так, чтобы [восемь меток](../tools/so101_lab/reference/SO101-crosses8.json) оставались видны. Проверьте наложение и подтвердите привязку. Для разметки мышью добавьте `ARGS="--manual"`. После перемещения камеры или основания повторите калибровку. Обе команды preview используют живые наблюдения без движения руки.

**Следующие команды могут двигать робота.** Запускайте по одной под наблюдением оператора. Освободите рабочую зону и проверьте доступ к аварийной остановке. Подтверждайте движение только после проверки плана.

```bash
make pick
make collect-real ARGS="--episodes 1"
make vla MODEL=S_dense500_90k K=40 ARGS="--seconds 10"
make vla MODEL=SR_dense500_90k_planner K=30 ARGS="--seconds 10 --offer-correction"
make dagger MODEL=R_planner_30k K=20 ARGS="--seconds 10"
```

`pick` рассчитывает траекторию MPlib и проверяет её в SIM. `collect-real` записывает пару SIM/REAL. Опция `--offer-correction` предлагает подхват после штатной остановки модели. `dagger` включает это предложение и серию попыток. Для каждого подхвата требуется отдельное подтверждение.

Экспортируйте принятые планировочные демонстрации и коррекции раздельно. Три конфигурации обучения используют исходные наборы SIM и REAL без DAgger.

```bash
make collect-export ARGS="--kind planner --out outputs/planner_export"
make collect-export ARGS="--kind correction --out outputs/correction_export"
```
