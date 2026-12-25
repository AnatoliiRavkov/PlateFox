# Examples

Install once, then run any script with `--help`:

~~~text
python -m pip install "platefox[video,opencv]"
platefox models download ua-balanced
~~~

Most scripts take `--model`. `ua-balanced` is the default; `video_folder.py` uses `ua-dashcam` (download it the same way). Plates are personal data in many countries: check your rules before you store or send them.

| Script | What it does |
|---|---|
| [image.py](image.py) | Read one photo |
| [batch.py](batch.py) | Read several photos at once |
| [transit.py](transit.py) | Photos with red Ukrainian transit plates |
| [video.py](video.py) | List the plates of a video with times, write a marked copy |
| [video_frames.py](video_frames.py) | Loop over frames with your own logic |
| [video_folder.py](video_folder.py) | All videos of a folder or dashcam card into one CSV, resumable |
| [video_search.py](video_search.py) | Find one plate in videos, tolerating misread characters |
| [video_snapshots.py](video_snapshots.py) | A photo of every vehicle and an HTML page |
| [video_direction.py](video_direction.py) | Approaching or leaving |
| [video_blur.py](video_blur.py) | Hide plates in a video or photo before sharing |
| [webcam.py](webcam.py), [rtsp.py](rtsp.py) | USB and network camera |
| [multi_camera.py](multi_camera.py) | Two cameras at once |
| [live_window.py](live_window.py) | Window with marked live video |
| [gate.py](gate.py) | Allow-list for a gate or parking |
| [sqlite_log.py](sqlite_log.py) | Log of passing plates in SQLite |
| [webhook.py](webhook.py) | Send plates to your server as JSON |
| [http_server.py](http_server.py) | Local HTTP service: photo in, JSON out |

`ua_auto.py`, `compact_local.py` and `compact_accuracy.py` need separately trained local weights.

Without Python code:

~~~text
platefox video trip.mp4 --model ua-balanced
platefox video trip.mp4 --model ua-balanced --output marked.mp4 --report plates.csv --crops crops
platefox video trip.mp4 --model ua-balanced --start 60 --end 120 --roi 0 0.3 1 1
~~~
