# Binary wheel audit

Standard CPython, x64 Windows, glibc Linux x86_64/aarch64, and macOS arm64/x86_64. File listings reviewed, without installing every combination.

|Python|Windows|Linux x64 / ARM64|Apple Silicon|Intel Mac|
|---|---|---|---|---|
|3.10|listed|listed|listed|listed|
|3.11|listed|listed|listed|listed|
|3.12|installed Win10|listed|listed|listed|
|3.13|listed|listed|listed|listed|
|3.14|listed|listed|listed|ORT unconfirmed|

Evidence for direct dependencies by Python group

- [ORT 1.23.2](https://pypi.org/project/onnxruntime/1.23.2/#files) covers 3.10–3.13. [ORT 1.32.0](https://pypi.org/project/onnxruntime/1.32.0/#files) has regular 3.14 Windows amd64, manylinux_2_28 x64/aarch64 and macOS 14 arm64 files. No corresponding Intel Mac file seen for this release.
- [NumPy 2.2.6](https://pypi.org/project/numpy/2.2.6/#files) for 3.10–11 and [2.5.5](https://pypi.org/project/numpy/2.5.5/#files) for 3.12–14. [Pillow 12.1.1](https://pypi.org/project/pillow/12.1.1/#files) for 3.10 and [13.0.0](https://pypi.org/project/pillow/13.0.0/#files) for 3.11–14.
- Optional [OpenCV headless](https://pypi.org/project/opencv-python-headless/5.1.0.95/#files) lists cp37-abi3 for all five architectures. Check platform minimums and NumPy constraints with pip. PyAV is an additional optional dependency.

Listed means compatible architecture and ABI tags exist for individual direct dependencies. No full resolver, driver, OS edition, optional backend, free-threaded interpreter, musl or device guarantee. Windows Server, Windows 11 and Raspberry Pi 5 were not exercised. Use pip install --only-binary=:all: for dependencies on the target.
PlateFox 0.2.0rc1 [GitHub Actions](https://github.com/AnatoliiRavkov/PlateFox/actions/runs/49283202643) passed on Windows x64, Ubuntu x64 and ARM64 and macOS Apple Silicon for Python 3.10 through 3.14, plus Intel macOS on 3.10 through 3.13. These are hosted runners. No physical Raspberry Pi test.
