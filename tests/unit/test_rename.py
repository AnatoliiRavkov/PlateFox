"""Compatibility guarantees for applications migrating from PlateVision."""


def test_package_aliases():
    import platefox
    import platefox.ocr
    import platevision
    import platevision.ocr
    from platevision.types import PlateResult

    assert platevision.__version__ == platefox.__version__
    assert platevision.PlateRecognizer is platefox.PlateRecognizer
    assert PlateResult is platefox.PlateResult
    assert platevision.ocr is platefox.ocr
