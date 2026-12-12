# PlateVision 0.1.0a1

[English](README.md) · [Русский](README_RU.md) · [Українська](README_UK.md)

Экспериментальная офлайн-библиотека ANPR. Встроенный профиль synthetic обучен на отрисованных номерах с простым фоном. Работа на дорожных фотографиях и специальных номерах не подтверждена. Не используйте для автоматического принятия решений.

## Установка

Создайте окружение Python x64, предпочтительно 3.12. Запускайте из корня проекта. Вторая команда добавляет видео и OpenCV для USB-камер, CLAHE и коррекции перспективы.

~~~text
python -m pip install .
python -m pip install ".[video,opencv]"
platevision doctor
platevision models verify
~~~

Обязательны NumPy, Pillow и ONNX Runtime. GPU и фреймворки обучения не нужны. Доступность бинарных пакетов и ограничения ОС описаны в [docs/platforms.md](docs/platforms.md).

## Проверка на сгенерированных данных

~~~text
python -m training.generate local/demo --count 4 --plates 2
platevision recognize local/demo/20000.jpg --country UA --output local/results.json --annotate local/marked.jpg --crops local/crops
platevision recognize local/demo --output local/results.csv
platevision recognize local/demo --output local/results.jsonl
platevision benchmark --image local/demo/20000.jpg --device cpu
~~~

~~~python
from platevision import PlateRecognizer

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
platevision video input.mp4 --output result.mp4
platevision stream 0 --fps 5
~~~

~~~python
import os
from platevision import PlateRecognizer

with PlateRecognizer(intra_op_num_threads=1) as r:
    for event in r.stream(os.environ["CAMERA_URL"], fps=5, timeout=5,
                          deduplicate=True, reconnect=True, min_confirmations=2,
                          max_track_age=10, voting_window=7):
        print(event.track_id, event.confidence)
~~~

Задайте CAMERA_URL с адресом RTSP или HTTP. В очереди остаётся последний кадр. Выходное видео без звука. USB-драйвер может блокировать чтение. Для каждой камеры используйте отдельный трекер, как в [examples/multi_camera.py](examples/multi_camera.py).

## Модели и диагностика

Встроенные модели работают без сети. Профили nano, balanced и accurate используют непроверенные внешние веса. До скачивания изучите лицензии. Флаг доверия применяйте только после независимой проверки источника детектора. Для своих моделей передайте model=(detector_json, ocr_json).

~~~text
python -m pip install ".[hub]"
platevision models download balanced --trust-first-download
platevision models verify balanced
platevision doctor --model balanced
~~~

При отсутствии файлов проверьте кэш и повторите разрешённую загрузку. Если результат пуст, проверьте detect, затем OCR на вырезке, освещение, наклон и резкость. device принимает auto, cpu, cuda, directml, coreml и openvino. При недоступности провайдера выводится предупреждение и выбирается CPU. Устанавливайте только один вариант ORT. [GPU / JSON](docs/models.md) · [Лицензии](MODEL_SOURCES.md)

## Разработка, обучение и экспорт

Запускайте в рабочей копии. Обучение заменяет ONNX и JSON в проекте. Используйте независимую тестовую выборку. Для INT8 нужен extra training и новый хеш.

~~~text
python -m pip install -e ".[dev]"
python -m pytest
python -m training.train
python -m training.train_corners
python -m training.quantize src/platevision/models/glyph.onnx local/optimized.onnx
python -m benchmarks.evaluate local/demo/labels.jsonl
python -m build
~~~

[Замеры](BENCHMARK.md) · [Ограничения и планы](ROADMAP.md)
