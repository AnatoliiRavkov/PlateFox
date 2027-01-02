# PlateFox 0.5.10

PlateVision теперь называется PlateFox. Устанавливайте пакет с PyPI в чистом окружении. Старые импорты и команда platevision работают. Устанавливайте только один из двух пакетов в окружение.

[English](README.md) · [Русский](README_RU.md) · [Українська](README_UK.md)

Экспериментальная офлайн-библиотека ANPR. Встроенный профиль synthetic обучен на отрисованных номерах с простым фоном. Работа на дорожных фотографиях и специальных номерах не подтверждена. Не используйте для автоматического принятия решений.

## Установка

Создайте окружение Python x64, предпочтительно 3.12. Для установки из исходников выполните `python -m pip install .` в корне проекта. Вторая команда добавляет видео и OpenCV для USB-камер, CLAHE и коррекции перспективы.

~~~text
python -m pip install platefox
python -m pip install "platefox[video,opencv]"
platefox doctor
platefox models verify
~~~

Обязательны NumPy, Pillow и ONNX Runtime. GPU и фреймворки обучения не нужны. Доступность бинарных пакетов и ограничения ОС описаны в [docs/platforms.md](docs/platforms.md).

## Проверка на сгенерированных данных

~~~text
python -m training.generate local/demo --count 4 --plates 2
platefox recognize local/demo/20000.jpg --country UA --output local/results.json --annotate local/marked.jpg --crops local/crops
platefox recognize local/demo --output local/results.csv
platefox recognize local/demo --output local/results.jsonl
platefox benchmark --image local/demo/20000.jpg --device cpu
~~~

~~~python
from platefox import PlateRecognizer

with PlateRecognizer(device="cpu", country="auto", offline=True,
                     detection_threshold=0.4, recognition_threshold=0.7,
                     return_crop=True) as r:
    path = "local/demo/20000.jpg"
    results = r.recognize(path)
    boxes = r.detect(path)
    batch = r.recognize_batch([path, "local/demo/20001.jpg"])
    marked_bgr = r.annotate(path, results)
    for p in results:
        print(p.to_json())
        crop_result = r.recognize_plate(p.crop)
~~~

Принимаются пути, байты файла и массивы uint8 BGR. Координаты xyxy не включают правую и нижнюю границы. Confidence равен произведению оценки области и среднего по символам, без калибровки. raw_text хранит вывод OCR. Неизвестные поля равны None. JSON не содержит пиксели. В комплекте только часть шаблонов UA. Отключение через validate=False. Для новой страны скопируйте JSON UA в свой countries_dir и измените code, regions и formats.

## Видео и камеры

~~~text
platefox video trip.mp4 --model ua-balanced
platefox video trip.mp4 --model ua-balanced --output marked.mp4 --report plates.csv --crops crops
platefox video trip.mp4 --model ua-balanced --start 60 --end 120 --roi 0 0.3 1 1
~~~

~~~python
from platefox import PlateRecognizer

with PlateRecognizer(model="ua-balanced", device="cpu", intra_op_num_threads=2) as r:
    for plate in r.read_video("trip.mp4", output="marked.mp4"):
        print(plate.text, plate.start, plate.end)

    for frame in r.iter_video("trip.mp4", fps=5):
        for plate in frame.plates:
            print(frame.time, plate.track_id, plate.text, plate.bbox)
~~~

read_video возвращает по одной строке на каждый проехавший номер, iter_video отдаёт кадры для своей логики. Оба метода экспериментальные. Номер попадает в список после двух одинаковых чтений (min_readings). Для коротких роликов с быстрыми машинами может понадобиться fps больше 5. Сначала установите `platefox[video,opencv]` и выполните `platefox models download ua-balanced`. Готовые скрипты: папка с видео, поиск номера, снимки машин, скрытие номеров, шлагбаум, SQLite, webhook и локальный HTTP-сервис, см. [examples](examples/README.md).

Камера:

~~~text
platefox stream 0 --fps 5
~~~

~~~python
import os
from platefox import PlateRecognizer

with PlateRecognizer(intra_op_num_threads=1) as r:
    for event in r.stream(os.environ["CAMERA_URL"], fps=5, timeout=5,
                          deduplicate=True, reconnect=True, min_confirmations=2,
                          max_track_age=10, voting_window=7):
        print(event.track_id, event.confidence)
~~~

Задайте CAMERA_URL с адресом RTSP или HTTP. В очереди остаётся последний кадр. Выходное видео без звука. USB-драйвер может блокировать чтение. Для каждой камеры используйте отдельный трекер, как в [examples/multi_camera.py](examples/multi_camera.py).

## Модели и диагностика

Профили nano, balanced и accurate сверяют SHA256 при загрузке. На двух открытых фотографиях все три профиля прочитали три номера. Этой проверки недостаточно для оценки точности на дорогах. Перед использованием проверьте лицензии весов. Для видео на CPU попробуйте preprocessing="opencv" и intra_op_num_threads=2. По умолчанию используется Pillow.

~~~text
python -m pip install "platefox[opencv]"
platefox models download balanced
platefox models verify balanced
platefox doctor --model balanced
platefox recognize car.jpg --model balanced --preprocessing opencv --threads 2
~~~

При отсутствии файлов проверьте кэш и повторите разрешённую загрузку. Если результат пуст, проверьте detect, затем OCR на вырезке, освещение, наклон и резкость. device принимает auto, cpu, cuda, directml, coreml и openvino. При недоступности провайдера выводится предупреждение и выбирается CPU. Устанавливайте только один вариант ORT. [GPU / JSON](docs/models.md) · [Лицензии](MODEL_SOURCES.md)

## Разработка, обучение и экспорт

Запускайте в рабочей копии. Обучение заменяет ONNX и JSON в проекте. Используйте независимую тестовую выборку. Для INT8 нужен extra training и новый хеш.

~~~text
python -m pip install -e ".[dev]"
python -m pytest
python -m training.train
python -m training.train_corners
python -m training.quantize src/platefox/models/glyph.onnx local/optimized.onnx
python -m benchmarks.evaluate local/demo/labels.jsonl
python -m build
~~~

[Замеры](BENCHMARK.md) · [Ограничения и планы](ROADMAP.md)
При recover=True и нулевом padding библиотека повторяет OCR для выровненных по углам номеров с уверенностью от recognition_threshold до 0,9 (исключая 0,9). Добавляет по 2,5% с каждой стороны и принимает повторное чтение при уверенности от 0,9. Это увеличивает время обработки.
Для локального OCR v4 (ua_cnn) включите ua_stacked=True в PlateRecognizer. Нужен OpenCV. Для компактных номеров с двумя или тремя строками библиотека собирает пары букв и четыре цифры в одну строку. Режим экспериментальный, для этой выборки лучше подходит Balanced.

Экспериментальный режим для локальных моделей после train_compact.cmd (требует подготовленные данные AUTO.RIA, веса v4 и зависимости обучения). Второй OCR загружается при обработке компактных вариантов. Веса не входят в пакет.

```python
from platefox import PlateRecognizer

with PlateRecognizer(
    detector_manifest="local/detection-v2/full/detector.json",
    ocr_manifest="local/cnn-v4/ocr-perspective.json",
    compact_ocr_manifest="local/compact/experiment/ocr.json",
    adaptive_zoom=True, recover=True, offline=True, preprocessing="opencv",
) as reader:
    results = reader.recognize("car.jpg")
```
При adaptive_zoom=True параметр zoom_threshold=0.25 сокращает число повторных проверок слабых кандидатов. По умолчанию 0.10. Если zoom_threshold не ниже detection_threshold, повторная проверка отключена. На других камерах возможны пропуски слабых номеров.
Опция low_light_retry=True (нужен OpenCV) повторяет детекцию на кадрах со средней яркостью ниже 100 после локального выравнивания CLAHE. Новая рамка принимается, только если в исходном кадре на том же месте уже было слабое предложение. Работает с профилями Hub. По умолчанию выключена: на уже использованных ночных кадрах WOG recall вырос со 101 до 108 из 157 (ua-balanced с прежним, меньшим детектором) и со 106 до 113 (ua-accurate), но тёмные кадры обрабатываются примерно вдвое дольше, а доля ложных срабатываний ночью не измерена. Подробности в BENCHMARK.md.
С ua-auto или ua_1995_manifest опция ua_format_route=(-3, 2) выбирает поколение номера по одному дешёвому проходу каждой OCR и запускает оба распознавателя только для неясных вырезок (5,7% тестовых). На 4144 уже использованных вырезках AUTO.RIA среднее время OCR снизилось с 24,0 до 13,1 мс, точных чтений на одно меньше (3966 против 3967). По умолчанию выключена.
Для видеофайлов stream использует время записи для deduplication_seconds. Опция reuse_identical=True экономит повторный инференс только при полном совпадении соседних обработанных кадров. Хранит копию последнего кадра и результатов для каждого потока. Повторы учитываются при подтверждении трека. Для обычной движущейся сцены оставьте опцию выключенной.
Для повышения точности на компактных номерах добавьте compact_retry=True в PlateRecognizer. Если результат пуст или уверенность OCR компактного номера ниже 0,99, режим повторит детекцию на фрагментах с порогом до 0,15. Для замены требуется IoU не ниже 0,5 и рост уверенности OCR. На пустом результате требуется уверенность OCR от 0,9. Обработка медленнее, возможны ложные срабатывания. Не применяется вместе с tile_size или multiscale и для кадров с длинной стороной менее 320 пикселей.

### Резервное распознавание

При наличии локальных весов v2, v4, Compact v1 и кэша Balanced запустите из корня проекта после установки библиотеки.

```powershell
python examples/compact_accuracy.py car.jpg
python examples/compact_accuracy.py car.jpg --light
```

Основной распознаватель вызывает переданный через fallback экземпляр PlateRecognizer при отсутствии результатов или если хотя бы у одного номера recognition_confidence ниже fallback_threshold (по умолчанию 0,95). При пустом результате используется ответ резерва. Для замены слабого результата требуется пересечение рамок IoU от 0,5 и более высокая уверенность OCR. Оценки разных моделей не калиброваны. При пакетной обработке повторно обрабатываются только нужные кадры. Резервный экземпляр закрывает вызывающий код. Параметр действует для recognize и recognize_batch. Не включён по умолчанию.

С флагом --light используется тот же детектор v2 в отдельной сессии и внешний OCR cct_xs_v1_global. Без флага резерв использует также внешний детектор Balanced. Веса не включены в пакет, статус лицензий внешних весов не подтверждён. Метрики и ограничения приведены в BENCHMARK.md.

### Компактные украинские номера только с локальными моделями

В корне подготовленного проекта с установленной библиотекой и четырьмя локальными ONNX-моделями выполните

```powershell
python examples/compact_local.py car.jpg
```

Профиль использует детектор v2, однострочный OCR v4, Compact v1 и новый OCR для двух и трёх строк. Внешний резервный распознаватель не подключается. Веса не входят в wheel. Код сборки профиля находится в examples/compact_local.py. При пустом результате или уверенности OCR ниже 0,99 параметр field_ocr_manifest включает дополнительный проход на нескольких масштабах и наклонах. Повторная проверка использует также слабые предложения детектора от 0,08. Для принятия чтения требуется уверенность OCR от 0,9. Порог не является гарантией достоверности. Режим рассчитан на фотографии, может быть медленным для видеопотока и не включён по умолчанию.

Для воспроизведения обучения четвёртой модели запустите train_fields.cmd с подготовленным кэшем local/compact, метаданными AUTO.RIA, кэшем v2, контрольной точкой v4 и установленными зависимостями обучения. Подробности проверки см. в BENCHMARK.md.
Быстрый локальный режим запускается командой python examples/compact_local.py car.jpg --fast. Используются те же четыре файла весов. Параметр field_candidates=6 ограничивает число проверяемых рамок на весь кадр, сокращает число преобразований и пропускает повторную проверку перекрывающихся рамок при уверенности от 0,97. На кадрах с несколькими автомобилями это может привести к пропускам. Режим отключает recover и compact_retry и устанавливает zoom_threshold=0.25. Среднее время на тестовой выборке ниже 100 мс, отдельные кадры требуют больше времени.
В режиме --fast синяя полоса исключается только слева. Для почти квадратных рамок модель чтения строк целиком может получить предпочтение при разнице уверенности до 0,02. На 214 фотографиях, используемых при настройке, получено 205 точных чтений и 202 точных чтения без дополнительных результатов. Это не независимая оценка точности.

### Трёхстрочные номера Украины

При наличии четырёх локальных моделей из examples/compact_local.py запустите
`python examples/compact_local.py car.jpg --fast --three-row-retry`.
Опция three_row_retry=True требует field_ocr_manifest. Для спорных почти квадратных областей OCR повторно читает три строки по отдельности и объединяет наиболее уверенные ответы. Это увеличивает задержку. По умолчанию опция выключена.

### Экспериментальный OCR для украинских номеров 1995 года

Для уже вырезанных однострочных номеров из пяти цифр и двух букв используйте отдельный профиль. Он требует локальные файлы проекта. Веса не включены в wheel.

```python
from platefox import PlateRecognizer

with PlateRecognizer(
    device="cpu", offline=True,
    detector_manifest="local/detection-v2/full/detector.json",
    ocr_manifest="local/ua1995/pilot/ocr.json",
) as reader:
    plate = reader.recognize_plate("crop.jpg")
    if plate is not None:
        print(plate.text)
```

На Windows в рабочем окружении проекта с зависимостями обучения, local/cnn-v4/state.pt и установленным пакетом запустите `train_ua1995.cmd`. Пилот использует каждый шестой блок по 256 изображений train. Флаг `--full` включает весь train и пишет в отдельную папку full. Проверка пилота на ранее сохранённом тестовом наборе с локальными метаданными AUTO.RIA выполняется из корня проекта командой `python -m benchmarks.ua1995 --manifest local/ua1995/pilot/ocr.json`. Формат выбирается вручную.
Для полной модели UA-1995 укажите ocr_manifest="local/ua1995/full/ocr-refined.json". Профиль повторно читает сомнительные фрагменты до коррекции перспективы и требует дополнительных вычислений. Базовый профиль доступен в той же папке как ocr.json.
В исходной версии после 0.1.0a2 профиль local/ua1995/full/ocr-trimmed.json дополнительно проверяет обрезку по вертикали при низкой уверенности. Для существующего ocr-refined.json можно сохранить копию рядом с теми же весами, добавив поле "trim_vertical": true.
Для голосования по символам в локальной версии используйте local/ua1995/full/ocr-vote.json. Это копия ocr-trimmed.json с дополнительным полем "glyph_vote": true. Для замены символов требуется подтверждение полного текста большинством вариантов вырезки.

### Автовыбор однострочного украинского формата

В локальной версии с OpenCV и тремя подготовленными манифестами запустите `python examples/ua_auto.py crop.jpg` из корня проекта. Эквивалент в CLI

```
platefox recognize crop.jpg --cropped --detector-manifest local/detection-v2/full/detector.json --ocr-manifest local/cnn-v4/ocr-perspective.json --ua-1995-manifest local/ua1995/full/ocr-vote.json
```

В Python передайте пути в detector_manifest, ocr_manifest и ua_1995_manifest. Последний параметр включает сравнение двух моделей. Метод recognize_plate принимает уже вырезанный номер. Система сравнивает первые две позиции и использует уверенность всей строки в спорных случаях. Конкурирующее чтение сохраняется в alternatives. При включённой валидации plate_type может содержать ua_1995_candidate или ua_standard_candidate. Выбор формата сам по себе не подтверждает страну. Для заранее известного формата быстрее пользоваться только нужным OCR. Веса для этого примера не входят в PyPI 0.1.0a2.
Локальная версия 0.1.0a4 поддерживает [каталог моделей](docs/model-hub.md) и импорт проверенных весов из папки. Для профилей ua-* установите OpenCV. Веса ua-* распространяются по лицензии CC BY 4.0 (код остаётся под MIT) через релиз ua-models-v1 на GitHub, загрузка с проверкой SHA256. Они обучены только на наборах AUTO.RIA Numberplate (ARS Online OU, CC BY 4.0), включая ночной набор Oleksandr Reikin (WOG). При распространении весов сохраняйте NOTICE.txt из релиза.

Стабильный API и ограничения перед 1.0: [docs/api-stability.md](docs/api-stability.md). Экспериментальные параметры могут измениться.
Профиль ua-accurate теперь ограничивает дополнительные повторы для компактных номеров 600 входами сети на кадр (retry_views='auto'). На уже использованных кадрах P95 снизился с 724 до 387 мс, а точных чтений компактных номеров стало на 3 из 214 меньше. retry_views=None возвращает прежние повторы без ограничения.
ua-auto выбирает между современным форматом и UA-1995 с помощью небольшой встроенной модели, которая учитывает и частоту кода региона (ua_format_prior=True). На уже использованных тестовых вырезках AUTO.RIA точность полного текста выросла с 95,73% до 96,40%. ua_format_prior=False возвращает прежнее правило.
Теперь распознаются и снимки крупным планом, где номер занимает весь кадр. Если ничего не найдено, а у изображения пропорции номера (ширина в 2,5–7 раз больше высоты), оно читается как вырезка номера; ответ принимается при уверенности OCR от 0,9 (closeup_ocr=True, False отключает).

Экспериментальная опция, по умолчанию выключена: weak_box_ocr=0.95 оставляет и рамку чуть ниже порога детектора (0,3–0,4), если OCR читает её не менее уверенно и она не пересекается с другой рамкой. Номеров находится чуть больше, но на небольшом наборе дорожных кадров большинство добавленных текстов оказались ошибочными.

Мелкие номера на широком кадре (видеорегистратор, дорожная камера): tile_size=720 вместе с tile_roi=(0, 0.28, 1, 0.94) один раз просматривает весь кадр и добавляет перекрывающиеся фрагменты только внутри этой области. Область задаётся долями кадра: слева, сверху, справа, снизу. Подберите её под свою камеру. Это медленнее одного прохода и находит больше номеров, но мелкие номера чаще читаются с ошибкой.

Профили ua-balanced и ua-auto используют более крупную модель поиска номера (ua-models-v6, CC BY 4.0). В ua-balanced она находит 124 номера вместо 101 из 157 на уже использованных ночных кадрах и точно читает 56 вместо 50 из 132 на двух наборах с видеорегистратора (ошибочных чтений 8 вместо 6). Кадр обрабатывается примерно вдвое дольше; в ua-nano осталась маленькая быстрая модель. После обновления снова выполните `platefox models download` для своего профиля (примерно на 4,5 МБ больше).

Профиль ua-dashcam собирает это для видеорегистратора: более крупная модель OCR (ua-models-v2, CC BY 4.0), tile_size=720, tile_roi=(0, 0.28, 1, 0.94) и recognition_threshold=0.98. Явно переданные аргументы заменяют эти значения. На 69 номерах из более поздних поездок той же камеры, по которой он настраивался: 48 точно, 3 с ошибкой, около 61 мс на кадр 1080p на двух потоках CPU. Проверен только на одной камере. `platefox models download ua-dashcam`, затем `PlateRecognizer(model="ua-dashcam")`.

Красные транзитные номера (экспериментально): `platefox models download ua-transit`, затем `PlateRecognizer(model="ua-auto", transit_plates=True)`. Модель обучена на настоящих и искусственных номерах. На 2074 настоящих вырезках, не использованных в обучении: 1956 верно, 13 с ошибкой.

Быстрые сети для ua-balanced, ua-auto, ua-dashcam и ua-nano на процессоре (экспериментально): `platefox models download ua-int8`, затем `PlateRecognizer(model="ua-auto", int8=True)` или `--int8`. На ноутбуке с AVX2 кадры регистратора обрабатывались быстрее: примерно на 22% с ua-balanced и ua-auto, на 12-13% с ua-dashcam и ua-nano. С ua-balanced и ua-auto из 132 номеров с одной камеры верно прочитано 67 до и после, ошибочных ответов на 2 больше.

Польские номера в одну строку (экспериментально): `PlateRecognizer(model="pl")`. На 102 проверочных вырезках 90 верно, 2 с ошибкой, 10 без ответа. Похожие номера других стран профиль может назвать польскими. Подробнее в docs/model-hub.md.
