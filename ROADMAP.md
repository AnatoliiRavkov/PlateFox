# Release gates
1. Secure licensed UA road photos, negatives and independent per-vehicle splits. Annotate old, diplomatic, military, trailer, electric, individual, motorcycle and transit types separately.
2. Verify third-party binaries, provenance and model outputs. Compare against Nomeroff and fast-alpr. Train a joint detector with landmarks and multilingual sequence OCR on real data.
3. Validate country prediction on diverse neighboring countries, calibrate scores and measure false positives. Add further markets only after collecting representative data.
4. Resolve provider packaging and test OS, ARM and Python matrix. Exercise reconnects, camera failures, prolonged operation, memory and concurrency. Validate GPU/INT8 accuracy.
5. Recheck distribution name and licenses before any publication.
