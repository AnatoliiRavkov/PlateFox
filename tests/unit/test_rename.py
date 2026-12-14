"""Compatibility guarantees for applications migrating from PlateVision."""


def test_package_aliases():
    import platevision.ocr
    from platevision.types import PlateResult

    import platefox
    import platefox.ocr
    import platevision

    assert platevision.__version__ == platefox.__version__
    assert platevision.PlateRecognizer is platefox.PlateRecognizer
    assert PlateResult is platefox.PlateResult
    assert platevision.ocr is platefox.ocr
