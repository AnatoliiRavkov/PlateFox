# Unreleased
ua-accurate takes 7 to 9 percent less time with exactly the same answers: 8-bit crops are normalized by a table of 256 values, their percentiles come from a histogram.

ua-accurate now drops readings with confidence below 0.9 (was 0.7); recognition_threshold=0.7 brings the old behavior back. On 483 earlier photos no correct answer was lost and wrong ones went from 10 to 7. On new dashcam trips: 37 exact before and after, wrong 6 to 5.

# PlateFox 0.5.10
The option int8=True (--int8) also works with ua-dashcam and ua-nano; run `platefox models download ua-int8` again after the upgrade. On 240 dashcam photos from one camera on a laptop with AVX2 ua-dashcam took 13 percent less time with the same 100 exact answers of 132 and 6 wrong instead of 7; ua-nano 12 percent less with 37 exact instead of 35. ua-accurate refuses the option: with INT8 networks it made twice as many mistakes on compact plates.

# PlateFox 0.5.9
New experimental option int8=True (--int8) for ua-balanced and ua-auto on a CPU, off by default: INT8 copies of the large detector and the road reader, package ua-int8 (`platefox models download ua-int8`). On dashcam photos it takes about 22 percent less time on a laptop with AVX2. On 132 labeled plates from one camera 67 were read exactly before and after; wrong answers went from 4 to 6 (ua-balanced) and from 5 to 7 (ua-auto). ARM and newer x86 CPUs can behave differently. Without the option nothing changes.

# PlateFox 0.5.8
The detector input in the shape of a wide frame now also works in ua-accurate, ua-nano and ua-dashcam. On 132 labeled dashcam plates from one camera: ua-accurate 58 to 65 read exactly, wrong 3 to 4; ua-nano 28 to 35, wrong 26 to 25, and 18 percent less time. ua-dashcam keeps its answers on 1080p and takes 4 percent less time; on the same photos reduced to 720p it takes 24 percent less, with a few other answers. 4:3 photos do not change. CPU only.

# PlateFox 0.5.7
ua-balanced and ua-auto read more plates in wide frames (16:9 and wider, also portrait phone video) and take less time: the detector gets a 576x352 picture instead of a 512x512 square with empty bars. On 132 labeled dashcam plates from one camera: 58 to 67 read exactly, wrong 3 to 4 (ua-balanced) and 5 to 5 (ua-auto). On video from another camera more plates were found, but not more read. 4:3 photos and other profiles do not change. CPU only.

# PlateFox 0.5.6
ua-dashcam takes about 15 percent less time per 1080p photo: the road area is searched in three tiles instead of four. On 132 labeled dashcam plates 100 were read exactly before and after, wrong answers went from 6 to 7. An explicit tile_size keeps the old overlap.

# PlateFox 0.5.5
The platefox command now uses 2 CPU threads by default instead of 1 (--threads 1 restores the old behavior). Answers do not change; ua-dashcam photos took 107 ms instead of 172 ms on average on a 2-core laptop. The default of PlateRecognizer is still 1.

# PlateFox 0.5.4
ua-auto is faster on hard frames with the same answers: a UA-1995 text is not read again when the modern text is sure. On 240 dashcam photos the slowest 5 percent took from 135-139 ms to 73-96 ms, on 2 cores with 2 threads.

# PlateFox 0.5.3
Video files are read faster with the same answers: the next frames are decoded while the current one is recognized, and idle network threads no longer spin. With --threads 2 an 8 s 1440p clip took 9.4 s instead of 14.1 s on a 2-core laptop and a third less CPU time.

# PlateFox 0.5.2
New experimental profile pl reads one-row Polish plates: PlateRecognizer(model="pl"). On 102 test crops 90 correct, 2 wrong, 10 without an answer. country="PL" checks Polish formats; other profiles do not change.

ua-auto and ua-balanced no longer return a text if one of its symbols has a confidence below 0.5. On 132 labeled dashcam plates wrong answers fell from 9 to 7 and from 8 to 5, correct ones did not change. A recognition_threshold below 0.5 lowers this limit too. For dashcam video use ua-dashcam.

# PlateFox 0.5.1
ua-auto and ua-1995 no longer return weak one-row UA-1995 texts, mostly invented on two-row plates: such a text now needs a confidence of 0.9, or 0.95 on a nearly square plate, instead of 0.7. On 214 photos of modern square plates wrong answers fell from 22 to 0; use ua-accurate to read these plates.

# PlateFox 0.5.0
ua-auto and ua-1995 read two-row 1995 plates (12345 above AB): car plates and tractor or trailer plates with cut corners. On 57 plates in whole photos, not used for OCR training: 0 to 37 read exactly, 1 wrong. New weights ua-models-v7 (0.7 MB); run models download again after upgrading. Results have plate_type ua_1995_candidate.

# PlateFox 0.4.0
New experimental video methods. read_video(path) returns one result per passing plate with start and end times and can write a marked copy; iter_video(source) yields frames with tracked plates for your own code. Both can read a part of the frame (roi) or of the file (start, end). See examples/README.md for 18 ready scripts.

platefox video now prints the plates or saves them with --report, and has --crops, --fps, --roi, --start, --end and --min-readings; --output became optional. It reads 5 frames per second by default (before: every frame; use --fps 0 for that), keeps boxes between them, and writes H.264. Portrait phone videos are read upright.

ua-balanced and ua-auto use a larger plate detector (ua-models-v6, trained on the CC BY 4.0 AUTO.RIA archive only). With ua-balanced, on previously used data: 101 to 124 of 157 plates found on WOG night frames, 50 to 56 of 132 dashcam plates read exactly (wrong 6 to 8). One frame takes about twice as long. Run models download again after upgrading (about 4.5 MB more). ua-nano, ua-accurate, ua-1995 and ua-dashcam keep the small detector.

# PlateFox 0.3.1
Video tracks follow a plate that moves by more than its own box between frames: the same text, or similar text in a near box of similar size, continues the track. Fewer repeated events for one plate, especially at low fps.

Red transit plates (transit_plates): an uncertain reading is repeated on a wider crop and on corners found by the red background, and needs two equal readings. New ua-models-v5 weights are trained on 25092 real plates (run models download ua-transit again), and dark or pale red plates are no longer skipped. On 2074 real crops not used for training: 1538 to 1956 exact, 40 to 13 wrong. On 286 plates in whole photos: 200 to 254 exact, 12 to 2 wrong.

# PlateFox 0.3.0
ua-balanced, ua-accurate and ua-auto use the larger ua-models-v2 OCR (run models download again after upgrading; about 4 MB more). It knows the letters D F G L Y Z and makes fewer mistakes. Plates seen from the side are no longer dropped, and uncertain readings are repeated with margins so tight corners do not cut the outer letters. Plates at a steep angle (crop down to 1.3 times wider than high) are stretched and read again.

New experimental option transit_plates=True (CLI --transit-plates) reads one-row red Ukrainian transit plates (12 AB 3456 or T1 AB 2345) with any ua- profile. Off by default; the weights are a separate download, models download ua-transit (ua-models-v4, CC BY 4.0). Trained on synthetic plates. On 286 real crops of 141 plates it read 254 exactly with 4 wrong. The earlier ua-models-v3 weights read the letter T as 7 and are replaced.

New experimental profile ua-dashcam for small plates in wide road frames: a larger OCR model, road tiles, recognition_threshold=0.98 and weak_box_ocr=0.98. Its OCR weights are published as ua-models-v2 (CC BY 4.0). The recognition_threshold default is now None and still means 0.7 for every other model.

New experimental option weak_box_ocr (off by default) keeps sub-threshold detector boxes (score 0.3-0.4) that OCR reads confidently. At 0.95 it found 14 more of 1501 plates on val, but on a small set of hand-labeled road frames it added 1 correct and 3 wrong texts.

New option tile_roi limits tile_size tiles to a part of the frame and adds one whole-frame pass. Without it tile_size works as before.

The UA-1995, compact and field readers no longer have to share the primary OCR alphabet. Each one decodes with its own.

# PlateFox 0.2.1
ua-auto chooses between modern and UA-1995 readings with a bundled selector that weighs region-code frequency (ua_format_prior, default on): full text on reused AUTO.RIA test crops 95.73% to 96.40%. Close-up photos where the plate fills the frame are read as one crop when nothing is detected (closeup_ocr, default on). Experiment records for OCR fine-tuning that did not improve accuracy.

# PlateFox 0.2.0
Ukrainian hub weights released under CC BY 4.0 with attribution (ua-models-v1). ua-accurate caps compact-plate retries per frame (retry_views, default 600; None restores unbounded). New experimental options: low_light_retry for dim frames and ua_format_route for cheaper UA format selection, both off by default. Draft API stability policy in docs/api-stability.md. Accuracy figures still come from reused development data.

# PlateFox 0.2.0rc1 (release candidate)
Five pinned Ukrainian profiles, verified offline import, shared asset caching and Pillow image input.

# PlateFox 0.1.0a3
Renamed the distribution, CLI and Python package to platefox. Legacy platevision entry points and cache paths remain supported. Added experimental dual-format Ukrainian OCR for local weights.

# 0.1.0a2
Added bundled synthetic Ukrainian readers, custom detector and OCR manifests, compact plate retries, UA-1995 training and optional original-crop refinement. Local research checkpoints and datasets are excluded.
Pinned external checkpoints, optional OpenCV BGR preprocessing, thread and cache controls, offline road tests and CPU profiling.

# 0.1.0a1
Initial offline synthetic models, Python API, CLI, streaming, evaluation and training tools. Experimental release, not validated for road use.
