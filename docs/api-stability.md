# API stability before 1.0

Status for 0.2.x. Proposal for the 1.0 freeze; the owner decides before 1.0.
`tests/unit/test_api_surface.py` fails when the stable part below changes, so
every change to it is deliberate and recorded here and in the changelog.

## Stable (kept compatible through 1.x after the freeze)

Imports: `from platefox import PlateRecognizer, PlateResult, Detection`.

`PlateRecognizer` arguments, in this order:
`device, country, model, detection_threshold, recognition_threshold, iou_threshold,
padding, tile_size, validate, return_crop, retry, model_dir, offline, auto_download,
intra_op_num_threads, inter_op_num_threads, countries_dir`, plus `preprocessing`.

Methods: `recognize`, `recognize_batch`, `recognize_plate`, `detect`, `annotate`,
`stream`, `close`, context manager use.

`PlateResult` fields: `text, raw_text, confidence, detection_confidence,
recognition_confidence, country, country_confidence, plate_type, bbox, corners,
char_confidences, alternatives, corrected, processing_ms, track_id, crop`, plus
`corrected_text`, `to_dict()`, `to_json()`. `Detection`: `bbox, confidence, corners,
contour_estimated`.

Model profiles: `synthetic` (default), third-party `nano`, `balanced`, `accurate`, and
PlateFox `ua-nano`, `ua-balanced`, `ua-accurate`, `ua-auto`, `ua-1995`. A profile name
keeps its meaning; new weights get a new catalog version with new SHA256 pins.

CLI: `platefox recognize | stream | video | benchmark | doctor | models
{list,download,verify,info,clear}` with `--model`, `--model-dir`, `--device`,
`--country`, `--preprocessing`, `--threads`, `--fps`, `--output`.
`platevision` stays an alias of `platefox` through 1.x.

`recognition_threshold` defaults to None: 0.7, 0.9 for ua-accurate, 0.98 for the experimental profile
`ua-dashcam`, or 0.9 for the experimental profile `pl`. These profiles are not part of the stable list.

## Experimental (may change or move in any 0.x or 1.x minor release)

Research switches, mostly Ukrainian-specific and measured only on reused
development data: `ua_stacked, ua_cyrillic, recover, ua_standard, ua_sequence,
ocr_manifest, secondary_ocr, refine_corners, multiscale, detector_manifest,
adaptive_zoom, compact_ocr_manifest, zoom_threshold, compact_retry, fallback,
fallback_threshold, field_ocr_manifest, field_candidates, three_row_retry,
ua_1995_manifest, low_light_retry, ua_format_route, retry_views, ua_format_prior, closeup_ocr, weak_box_ocr, tile_roi, transit_plates, transit_manifest, square_1995_manifest, corner_model, int8`, and
`recognize_ua_word`, `iter_video`, `read_video` and the module `platefox.video`. The matching CLI flags are experimental too.
Proposal for 1.0: make them keyword-only and document each with its measured
effect, or group them under one `options` object. Either way the stable
arguments above keep their names and positions.

## Known limitations to state in 1.0

- Accuracy figures come from AUTO.RIA data already used during development
  (BENCHMARK.md). No fresh, independently labeled camera set yet; no
  night negatives, so the night false-positive rate is unknown.
- Ukrainian formats only for the ua-* profiles; other countries use third-party
  or synthetic models with weaker validation.
- CPU-first. GPU providers are passed to ONNX Runtime but are not covered by CI.
- Live streams: bounded queue of one frame and reconnects are tested with
  synthetic files and a local stalled socket; no 24-hour run on a real camera yet.
- CI covers Windows x64, Ubuntu x64/ARM64 and macOS on hosted runners; no
  physical Raspberry Pi.
