"""Opt in by setting PLATEVISION_ROAD_CACHE to a prepopulated local directory."""
import os

import pytest

from benchmarks.road_cpu import EXPECTED, samples
from platevision import PlateRecognizer
from platevision.model_manager import ModelManager


@pytest.mark.parametrize("model", ["nano","balanced","accurate"])
@pytest.mark.parametrize("backend", ["pillow","opencv"])
def test_offline_road(model,backend,monkeypatch):
    root = os.getenv("PLATEVISION_ROAD_CACHE")
    if not root:
        pytest.skip("Run python -m benchmarks.road_cpu --download first")
    if backend == "opencv":
        pytest.importorskip("cv2")
    monkeypatch.setattr("platevision.model_manager.urlopen",
                        lambda *a,**k: pytest.fail("Offline mode used network"))
    images = samples(ModelManager(root,offline=True))
    with PlateRecognizer(model=model,model_dir=root,offline=True,device="cpu",
                         preprocessing=backend,return_crop=True) as r:
        batch = r.recognize_batch(images)
        for image,group,expected in zip(images,batch,EXPECTED):
            assert sorted(p.text for p in group)==expected
            assert sorted(p.text for p in r.recognize(image))==expected
            for item in group:
                x,y,right,bottom = item.bbox
                assert item.crop.shape == (bottom-y,right-x,3)
                assert item.corners is None
        assert batch[0][0].country=="UA"
