import pytest

from benchmarks.evaluate import distance, evaluate


def test_metrics():
    assert distance("ABC","AC")==1
    box = {"text":"ABC","bbox":[0,0,100,20],"detection_confidence":.8}
    gt = [{"image":"a","plates":[box]},{"image":"b","plates":[]}]
    pred = {"a":[box,box],"b":[box]}
    stats = evaluate(gt,pred)
    assert stats["map50_95"]==1 and stats["precision"]==pytest.approx(1/3)
    assert stats["negative_frame_fpr"]==1
    with pytest.raises(ValueError):
        evaluate(gt,{})
