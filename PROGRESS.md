# PlateVision 0.1.0a1
- Windows Python 3.12. Virtualenv recovered after service interruption. Outgoing pip and curl connections denied (10013). Local wheel cache provided ORT, Pillow, PyAV and NumPy, no cv2.
- Inspected upstream registries. Cannot validate external model bytes here. Building separate reproducible synthetic baseline with ONNX inference. No claim of road readiness.
- Next: test real photos, verify external assets and licenses, run platform matrix.

## Completed locally

1. Audited upstream repositories, file listings and Python wheel tags. No verified PyPI name availability. A [same-name GitHub project](https://github.com/mauricioscc/PlateVision) exists. Consider platevision-anpr only after checking availability. No publication.
2. Trained and exported region, glyph and optional corner graphs. Verified input signatures, SHA256, batched ORT CPU execution and Pillow rectification. Synthetic smoke image 20000.jpg returned CA6418BK and CA7132XC.
3. Added API, conservative UA syntax matching, CLI, metadata, annotation and crops. First pytest run encountered a Windows temp-directory ACL error. Project-local --basetemp resolved it.
4. Tested MP4 encode, decode, annotation, tracking, voting, and simulated network reconnect. No live camera test.
5. Implemented streaming generation, stress augmentation, box conversion, supervised fit, export, optimization and weight-only INT8. Verified optimized graph loads. Generic dynamic quantization via onnxruntime.quantization remains untested.
6. Fixed the blue-band training mismatch. Recorded separate development, final and stress measurements in BENCHMARK.md. Tests passed on Windows with Pillow fallback. Built wheel and sdist, installed from source and verified the wheel in .venv-check with PYTHONPATH unset. Verified pip check, doctor, two-plate JSON, video transcode and stream.

## Open release blockers

The shell could not reach GitHub or PyPI. Upstream metadata was available to the web research tool only. Local wheel cache lacks OpenCV, PyYAML, onnx, Ruff, mypy and pytest-cov. Consequently external checkpoint compatibility, OpenCV warp, accelerator providers, full CI, coverage and static checks are unverified. The real-photo acceptance gate remains open. The current classifiers are fitted to generated data. Stress results are poor on night and perspective. Next steps and missing country classes are tracked in ROADMAP.md.
