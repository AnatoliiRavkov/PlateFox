# PlateFox 0.5.10

PlateVision тепер має назву PlateFox. Установлюйте пакет із PyPI в чистому середовищі. Старі імпорти та команда platevision працюють. Установлюйте лише один із двох пакетів у середовище.

[English](README.md) · [Русский](README_RU.md) · [Українська](README_UK.md)

Експериментальна офлайн-бібліотека ANPR. Вбудований профіль synthetic навчений на згенерованих номерах із простим тлом. Роботу на дорожніх фото та спеціальних знаках не перевірено. Не використовуйте для автоматичного ухвалення рішень.

## Встановлення

Створіть середовище Python x64, бажано 3.12. Щоб установити з вихідного коду, виконайте `python -m pip install .` у корені проєкту. Друга команда додає відео й OpenCV для USB-камер, CLAHE та корекції перспективи.

~~~text
python -m pip install platefox
python -m pip install "platefox[video,opencv]"
platefox doctor
platefox models verify
~~~

Обов’язкові NumPy, Pillow та ONNX Runtime. GPU і фреймворки навчання не потрібні. Доступність бінарних пакунків і обмеження ОС описано в [docs/platforms.md](docs/platforms.md).

## Перевірка на згенерованих даних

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

Підтримуються шляхи, байти файлу й масиви uint8 BGR. Координати xyxy не включають праву й нижню межі. Confidence дорівнює добутку оцінки області й середнього за символами, без калібрування. raw_text зберігає результат OCR. Невідомі поля мають значення None. JSON не містить пікселів. У комплекті лише частина шаблонів UA. Вимкнення через validate=False. Для нової країни скопіюйте JSON UA у свій countries_dir та змініть code, regions і formats.

## Відео й камери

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

read_video повертає по одному рядку на кожен номер, що проїхав, iter_video віддає кадри для власної логіки. Обидва методи експериментальні. Номер потрапляє до списку після двох однакових прочитань (min_readings). Для коротких роликів зі швидкими авто може знадобитися fps понад 5. Спочатку встановіть `platefox[video,opencv]` і виконайте `platefox models download ua-balanced`. Готові скрипти: папка з відео, пошук номера, знімки авто, приховування номерів, шлагбаум, SQLite, webhook і локальний HTTP-сервіс, див. [examples](examples/README.md).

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

Задайте CAMERA_URL з адресою RTSP чи HTTP. У черзі залишається останній кадр. Вихідне відео без звуку. USB-драйвер може блокувати читання. Для кожної камери використовуйте окремий трекер, як у [examples/multi_camera.py](examples/multi_camera.py).

## Моделі й діагностика

Профілі nano, balanced і accurate перевіряють SHA256 під час завантаження. На двох відкритих фото всі три профілі прочитали три номери. Цього замало для оцінки точності на дорогах. Перед використанням перевірте ліцензії ваг. Для відео на CPU спробуйте preprocessing="opencv" та intra_op_num_threads=2. Типово використовується Pillow.

~~~text
python -m pip install "platefox[opencv]"
platefox models download balanced
platefox models verify balanced
platefox doctor --model balanced
platefox recognize car.jpg --model balanced --preprocessing opencv --threads 2
~~~

Якщо файлів немає, перевірте кеш і повторіть дозволене завантаження. За порожнього результату перевірте detect, потім OCR на фрагменті, освітлення, нахил і різкість. device приймає auto, cpu, cuda, directml, coreml і openvino. Якщо провайдер недоступний, бібліотека попереджає й вибирає CPU. Встановлюйте лише один варіант ORT. [GPU / JSON](docs/models.md) · [Ліцензії](MODEL_SOURCES.md)

Опція PlateRecognizer(low_light_retry=True) (потрібен OpenCV) повторює детекцію на кадрах із середньою яскравістю нижче 100 після локального вирівнювання CLAHE. Нова рамка приймається, лише якщо у вихідному кадрі на тому ж місці вже була слабка пропозиція. Працює з профілями Hub. Типово вимкнена: на вже використаних нічних кадрах WOG recall зріс зі 101 до 108 зі 157 (ua-balanced із попереднім, меншим детектором) і зі 106 до 113 (ua-accurate), але темні кадри обробляються приблизно вдвічі довше, а частку хибних спрацювань уночі не виміряно. Див. BENCHMARK.md.

З ua-auto або ua_1995_manifest опція ua_format_route=(-3, 2) обирає покоління номера за одним дешевим проходом кожної OCR і запускає обидва розпізнавачі лише для неясних фрагментів (5,7% тестових). На 4144 вже використаних фрагментах AUTO.RIA середній час OCR знизився з 24,0 до 13,1 мс, точних прочитань на одне менше (3966 проти 3967). Типово вимкнена.

## Розробка, навчання й експорт

Запускайте в робочій копії. Навчання замінює ONNX і JSON у проєкті. Використовуйте незалежну тестову вибірку. Для INT8 потрібен extra training і новий хеш.

~~~text
python -m pip install -e ".[dev]"
python -m pytest
python -m training.train
python -m training.train_corners
python -m training.quantize src/platefox/models/glyph.onnx local/optimized.onnx
python -m benchmarks.evaluate local/demo/labels.jsonl
python -m build
~~~

[Вимірювання](BENCHMARK.md) · [Обмеження й плани](ROADMAP.md)
Див. [каталог моделей](docs/model-hub.md) для встановлення українських профілів. Для них потрібен OpenCV. Ваги ua-* поширюються за ліцензією CC BY 4.0 (код лишається під MIT) через реліз ua-models-v1 на GitHub, завантаження з перевіркою SHA256 або з локальної теки. Їх навчено лише на наборах AUTO.RIA Numberplate (ARS Online OU, CC BY 4.0), зокрема нічному наборі Oleksandr Reikin (WOG). Під час поширення ваг зберігайте NOTICE.txt із релізу.

Стабільний API та обмеження перед 1.0: [docs/api-stability.md](docs/api-stability.md). Експериментальні параметри можуть змінитися.
Профіль ua-accurate тепер обмежує додаткові повтори для компактних номерів 600 входами мережі на кадр (retry_views='auto'). На вже використаних кадрах P95 знизився з 724 до 387 мс, а точних прочитань компактних номерів стало на 3 з 214 менше. retry_views=None повертає попередні повтори без обмеження.
ua-auto обирає між сучасним форматом і UA-1995 за допомогою невеликої вбудованої моделі, яка враховує й частоту коду регіону (ua_format_prior=True). На вже використаних тестових вирізках AUTO.RIA точність повного тексту зросла з 95,73% до 96,40%. ua_format_prior=False повертає попереднє правило.
Тепер розпізнаються й знімки великим планом, де номер займає весь кадр. Якщо нічого не знайдено, а зображення має пропорції номера (ширина в 2,5–7 разів більша за висоту), воно читається як вирізка номера; відповідь приймається за впевненості OCR від 0,9 (closeup_ocr=True, False вимикає).

Експериментальна опція, типово вимкнена: weak_box_ocr=0.95 залишає й рамку трохи нижче порогу детектора (0,3–0,4), якщо OCR читає її щонайменше так само впевнено і вона не перетинається з іншою рамкою. Номерів знаходиться трохи більше, але на невеликому наборі дорожніх кадрів більшість доданих текстів виявилися помилковими.

Дрібні номери на широкому кадрі (відеореєстратор, дорожня камера): tile_size=720 разом із tile_roi=(0, 0.28, 1, 0.94) один раз переглядає весь кадр і додає фрагменти з перекриттям лише всередині цієї області. Область задається частками кадру: ліворуч, зверху, праворуч, знизу. Підберіть її під свою камеру. Це повільніше за один прохід і знаходить більше номерів, але дрібні номери частіше читаються з помилкою.

Профілі ua-balanced і ua-auto використовують більшу модель пошуку номера (ua-models-v6, CC BY 4.0). В ua-balanced вона знаходить 124 номери замість 101 зі 157 на вже використаних нічних кадрах і точно читає 56 замість 50 зі 132 на двох наборах із відеореєстратора (помилкових прочитань 8 замість 6). Кадр обробляється приблизно вдвічі довше; в ua-nano залишилася маленька швидка модель. Після оновлення знову виконайте `platefox models download` для свого профілю (приблизно на 4,5 МБ більше).

Профіль ua-dashcam поєднує це для відеореєстратора: більша модель OCR (ua-models-v2, CC BY 4.0), tile_size=720, tile_roi=(0, 0.28, 1, 0.94) і recognition_threshold=0.98. Явно передані аргументи замінюють ці значення. На 69 номерах із пізніших поїздок тієї самої камери, за якою його налаштовували: 48 точно, 3 з помилкою, близько 61 мс на кадр 1080p на двох потоках CPU. Перевірено лише на одній камері. `platefox models download ua-dashcam`, потім `PlateRecognizer(model="ua-dashcam")`.

Червоні транзитні номери (експериментально): `platefox models download ua-transit`, потім `PlateRecognizer(model="ua-auto", transit_plates=True)`. Модель навчена на справжніх і штучних номерах. На 2074 справжніх вирізках, не використаних у навчанні: 1956 правильно, 13 з помилкою.

Швидкі мережі для ua-balanced, ua-auto, ua-dashcam і ua-nano на процесорі (експериментально): `platefox models download ua-int8`, потім `PlateRecognizer(model="ua-auto", int8=True)` або `--int8`. На ноутбуці з AVX2 кадри реєстратора оброблялися швидше: приблизно на 22% з ua-balanced і ua-auto, на 12-13% з ua-dashcam і ua-nano. З ua-balanced і ua-auto зі 132 номерів з однієї камери правильно прочитано 67 до і після, помилкових відповідей на 2 більше.

Польські номери в один рядок (експериментально): `PlateRecognizer(model="pl")`. На 102 перевірочних вирізках 90 правильно, 2 з помилкою, 10 без відповіді. Схожі номери інших країн профіль може назвати польськими. Докладніше в docs/model-hub.md.
