# PlateVision 0.1.0a2 (local)

Windows network access recovered. Pinned three YOLOv9-t detectors and two CCT OCR graphs. Downloaded and verified on Windows. Added optional direct BGR path and CLI thread and cache options. 32 tests passed with the real cache, including OpenCV warp and six offline profile/backend combinations. See BENCHMARK.md. Current blockers include licensing, representative data, camera reliability and read-only .git metadata. Next compare more real plates, negatives and regional variants.

## Historical notes for 0.1.0a1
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


## Road evaluation update

Terminal access to GitHub and PyPI now works. Verified the pinned photo download
in a second directory. Compared all three road profiles on 29 photos and
validated three local QDQ detectors. See BENCHMARK.md. Retain FP32 for CPU
latency. Next, evaluate two-line segmentation and a Ukrainian OCR alphabet
on a separate development set, then collect a fresh camera-separated test set.


## Compact plate retry

Added opt-in ua_stacked and --ua-stacked. Balanced improved from 2 to 4 exact
on five development photos. 39 tests passed with local public fixtures.
Next gate is independent evaluation and a Cyrillic-trained recognizer.
No new weights trained or published.


## Ukrainian suffix experiment

Trained and bundled ua_letters with a separate synthetic font test.
Added optional --ua-cyrillic and Python ua_cyrillic. Kept Latin pairs
when the initial read is complete. Re-ran the three road profiles and
41 tests with public fixtures. Need unseen Cyrillic photos and more
coverage of split marks before enabling this by default.


## Ukrainian words

Added explicit crop-only recognize_ua_word and --ua-word with mark grouping
and serif normalization. Verified 43 tests with all public caches enabled
including PLATEVISION_EXTRA_CACHE=local/extra-cache. See BENCHMARK.md for
separate photo and generated word results. Real custom word photos still needed.


## Mixed Ukrainian crop OCR

Added opt-in digits=True and --ua-mixed, separate lazy network, alternatives
and synthetic font checks. 45 tests passed including PLATEVISION_FONTS=local/fonts.
Road regression unchanged. Need real mixed plate data before enabling
automatic selection. Night and small-object evaluation remain open.


## Low-quality frames and video

Optional recover retries only empty frames. Fixed tile coverage along edges.
Delayed PyAV network conversion until after frame selection. Added degradation,
video decode and real batch regression tests. See BENCHMARK.md for limitations.
Next collect real night data and negative scenes and validate against live RTSP.


## Standard Ukrainian OCR experiment

Trained a compact 22-class classifier. Added explicit ua_standard, --ua-standard
and --cropped, lazy inference and detector-only profile resolution. Reran
the road crop and synthetic benchmarks separately. 51 tests passed. The
global reader remains preferred. Next focus on perspective and merged
components and collect new independent, licensed road examples.


## Whole-row experimental OCR

Trained ua_sequence on 8,192 generated rows, verified the ONNX forward pass,
added API and CLI selection and checked 54 tests. Re-ran benchmarks.standard
with disjoint training and evaluation strings. Retain global OCR for road
use. Next evaluate on independent real plate interiors and address
perspective, low resolution and rejection of non-plate images.

## AUTO.RIA discovery

Verified 2025 UA OCR archive index, embedded license and sample payloads. Next verify text labels, split overlap and input quality before fitting. See MODEL_SOURCES.md.


Windows train_ua.cmd runs 8 local fine-tuning epochs with cached ranges and epoch checkpoints. Pilot only executed. Full run pending.


Full AUTO.RIA run completed. Epoch 8 selected. Verified exported ONNX, parent and model hashes, disjoint retained labels and image hashes. Kept candidate local under local/autoria/full/best.
Prepared train_cnn.cmd, tested isolated 384-row pilot, resume, export and offline inference. Full training pending.
Full CNN training completed. Best epoch 17. Verified ONNX and SHA256. Keep local candidate, global default unchanged.


Prepared 71305 training crops with zero normalized pixel matches against retained val and test. Pilot, resume, CLI five-view inference and 55 tests passed. Full improve_cnn.cmd pending. Original local/cnn unchanged except added optional manifest and measurements.
CNN v2 finished, epoch 8 selected. Replayed both models on the same cached splits. Local candidate only.


Prepared train_cnn_v3.cmd with horizontal context, harder-slot weighting, small vertical distortions and five-view validation selection. Pilot export and restart checked. Full training pending.
CNN v3 completed. Epoch 7 selected. ONNX replay matches full results. Candidate remains local.


V3 perspective manifest tested. V4 pilot resumed and exported. Trial epoch fell from 92 to 91 exact on 96 validation samples so epoch zero retained. Full v4 run pending.
Full v4 completed, epoch 10 selected. ONNX replay and stress checks completed. Candidate remains local.


Implemented optional v4/v3 voting and competing alternatives. CLI smoke and 57 tests passed. Kept single-reader default given the small exact gain and lower slot accuracy.


Added opt-in full-frame plus tiled detection and contour corner retry. Checked CLI, one annotated road photo, controlled composites, 24 development frames, 59 tests. More independent geometry labels and negative frames needed.


Pilot corner network fitted on VIA data and tested in OpenCV and Pillow backends. Resume and ONNX export verified. 60 tests passed. Full run optional and not started.
Full corner training verified, best epoch 28 on 14311 training crops. ONNX, weight and cache hashes checked. Full model remains local.


Experimental joint CNN added, 627066-byte pilot exported and tested including restart. 62 tests passed. Full run pending. Default detector unchanged.
Full joint detector verified, epoch 21 of 30. Keep Balanced default. WOG recall needs improvement.


Detector v2 pilot exported with 512 grid, restart verified, 63 tests passed. Full run pending. V1 remains unchanged.
Full v2 ONNX (627143 bytes) and v1 passed checker and manifest SHA256. Shared-cache and UA results in BENCHMARK.md. Defaults unchanged. Next evaluate recall vs false positives on validation before locking thresholds.
Threshold sweep complete. Retain 0.40 as lowering to 0.39 adds false positives and no small hits on WOG. 52 tests passed, 12 skipped.
Optional adaptive_zoom added. Val gained 19 matches and 23 false positives. Keep off by default.
Applied 0.70 IoU for optional zoom. Local tune_zoom.cmd saves sweep and pytest summary to local/zoom-report.txt. No retraining.
Batched weak OCR retries across frames. 55 passed, 12 skipped. No stricter OCR cutoff adopted. Prioritize original resolution crops for OCR tests.
Recovery now retries marginal corner crops once with 2.5% padding unless custom padding is set. 56 tests passed, 12 skipped. Next validate on unseen original photos.
Added AUTO.RIA original photo benchmark. Main failure on compact boxes is OCR v4. Use Balanced for compact plates. No weights or defaults changed.
Added optional two- and three-row UA CNN assembly, 128/214 exact, 59 tests passed and 12 skipped. No retraining. Remaining failures include weak segmentation and missed detections.
Compact OCR now aligns individual glyphs as well as full groups and skips duplicate boxes. Rejected extra shear and adaptive threshold trials. Full-frame exact 153/214. 60 tests passed, 12 skipped.
Preserved narrow glyph margins. Added bbox fallback for uncertain compact perspective crops. 61 passed, 12 skipped. Did not adopt rotation or voting. Single regression in paired comparison. No weights changed.
Fixed compact retry eligibility after warped aspect errors. Added regression test and --recover benchmark switch. Reject extra padding due to regressions.
Compact specialist exported and checked against PyTorch at two batch sizes. Optional compact_ocr_manifest routes stacked reconstruction only. No default changes. Candidate gains exact reads but loses spatial matches and standalone single-line accuracy.
Compact v2 candidate in local/compact/v2/ocr.json. Reproduce with train_compact_v2.cmd using existing cached data. Initialized from v4, 3 epochs, 680 AUTO.RIA train frames, 5632 retained views including seeded detector corner perturbations and resolution loss. Manifest records provenance. ONNX export parity checked. No benchmark or promotion per user request. Next compare with v1 on held-out full frames before adoption.
Compact OCR v3 trained from v4 using train_compact_v3.cmd. AUTO.RIA 680 train frames, 7222 retained views including synthetic low exposure, directional motion and noise. Weights in local/compact/v3, no default change. Verified export parity, manifest hashes and offline CPU batch of three without torch. 65 passed, 12 skipped. Accuracy evaluation deferred by request. Compare real night photos separately from augmented data.
One-line OCR v5 candidate in local/cnn-v5/ocr.json. Reproduce via train_cnn_v5.cmd with v4 parent and AUTO.RIA OCR cache. 4096 train crops, two epochs with v4 clean-target distillation, random low resolution, blur and noise. Export parity and offline batch smoke check with compact v3 passed. No change of defaults. Accuracy comparison deferred by request.
Paired comparison complete. Retain v4 and original Compact for general use. Small gains for v5 only under simulated degradation. Ruff passed and 65 tests passed, 12 skipped.
CTC pilot ONNX 825571 bytes, 16 steps and attention. Export and resume verified. Kept v4 as primary. train_ctc.cmd --full prepared but not run. Training requires existing CNN dependencies, v4 state and AUTO.RIA caches.
Full CTC export checked with ONNX checker, SHA256 and real inference. Constant folding warnings did not block export. Keep v4 primary. 66 tests passed, 12 skipped.
Added optional CTC perspective retry and normalized blank weighting. Generated local/ctc-full/ocr-tuned.json. Original model and default unchanged.
Opt-in local/cnn-v4/ocr-refined.json adds geometric retries for low-confidence positions. No additional weights. Retain defaults due to extra CPU time.
Optional local/cnn-v4/ocr-adaptive.json skips expensive geometry when every glyph is confident. No model changes. Reproduce with python -m benchmarks.refine_rows then python -m benchmarks.adaptive_rows.
Optional zoom_threshold=.25 verified on full v2 validation and WOG, default .10 unchanged. Local INT8 detector slower on this CPU, left experimental. 69 passed, 12 skipped.
Optimized BGR/BGRA conversion and blue mask with OpenCV, retained Pillow fallback. Verified byte parity on 27 real crops and threshold behavior in unit tests. 74 passed, 12 skipped.
Video files now use media time for tracking and drift-free FPS sampling. Optional exact frame reuse with per-stream bounded cache. 75 passed, 12 skipped.
Optional compact_retry added, 177/214 exact with recovery. Tested through public API. 77 passed and 12 skipped.
Added optional caller-owned fallback and examples/compact_accuracy.py. Reused validation accuracy 201/214 with Balanced backup or 196/214 with v2 + external OCR backup. In-house only remains 177/214. No default change. 79 passed, 12 skipped. Need fresh locked test data.
Verified local-only compact example profile twice at 193/214 target exact, 189/214 single exact. Additional computation substantial. Four weights SHA256 checked. 82 passed and 12 skipped. No default change. Next verify on fresh camera-separated data and reduce slow retries.
Bounded compact CPU profile verified twice via API and benchmark. 193/214 with means below 85 ms. 95% and P95 below 100 ms not reached. Rejected fields-v2 candidate. 84 passed, 12 skipped. More independent labels, including hard angles and Z outside the 22-character alphabet, needed for further validation.
Local fast profile verified twice at 205/214, 202 single. Fixed excessive blue suppression and adjusted near-square arbitration. Exploratory glyph CNN trained on 8712 AUTO.RIA-derived character samples, not used in the profile due to regressions. 86 tests passed and 12 skipped. Next verify on unseen vehicles and measure false positives on negatives.

### Compact UA OCR
Optional row consensus, cached detector proposals plus two additional views. Six views alone lost one correct reading. AUTO.RIA development photos 208/214, strict 205/214. No retraining. 89 tests passed, 12 skipped. Next address missing detections and alphabet coverage, then evaluate on disjoint labeled photos.

### Wide compact retry
Same AUTO.RIA development set and command as above. Low-confidence wide crops now require two agreeing proposals for three-row recovery. Exact 209/214 (97.66%), single exact 206/214, matched 212, outputs 215. Mean/median/P95 132.44/65.96/397.09 ms with concurrent test activity. No retraining. 90 passed, 12 skipped. Two missing outputs still lack reliable OCR consensus.

### Missing narrow plates
Same AUTO.RIA development photos and command. With --three-row-retry, empty results can be recovered by agreement on a complete sequence across at least three overlapping proposals. Exact 210/214 (98.13%), matched 213, single exact 207, outputs 216. Mean/median/P95 127.55/60.08/372.59 ms with concurrent tests. 91 passed, 12 skipped. No retraining. Next validate on independent negatives and unseen vehicles.

### Two-row recovery under oblique views
Same AUTO.RIA development photos and command. Empty-result retry now checks up to three spatial groups, requiring matching full text from two rectifications for the two-row fallback. Matched 214/214, exact 211/214 (98.60%), single exact 208/214 (97.20%), 217 predictions. Mean/median/P95 145.4/66.81/476.54 ms with concurrent tests. 93 passed, 12 skipped. No retraining. Parameters explored on this set, so independent evaluation including negative images is needed.

### Horizontal zoom and two-row consensus
Same AUTO.RIA development set and --three-row-retry command. For uncertain crops, vote by row at several widths and require full-text support from two crops. Matched 214/214, exact 212/214 (99.07%), single exact 209/214 (97.66%), 217 predictions. Mean/median/P95 127.53/56.22/411.06 ms with concurrent tests. 94 passed, 12 skipped. No retraining. Zoom parameters selected after examining errors on these photos. This does not establish 99% on new vehicles. Next evaluate on independent data and audit extra detections.

### UA-1995 separate OCR baseline
Run python -m benchmarks.ua1995 and repeat with --ctc from the project with existing local models, training metadata and detector annotation caches. AUTO.RIA 2023-02-06 UA-1995 test split, 3579 crops, first occurrence per canonical plate in ZIP order, 2088 unique labels after filtering against local OCR training hashes/texts and available detector train/val texts. Camera and vehicle independence unknown. All labels have five digits and two letters. Frozen v4 fixed eight-slot OCR returned 2044 answers, 0 exact. Local ctc-full returned 2024, 22 exact (1.05% of 2088). No detection or training. Separate from modern compact development scores. Next train a seven-slot OCR on train only, tune on val, exclude test identities. Tests 94 passed, 12 skipped.

### UA-1995 pilot
Transferred local v4 features and head with no horizontal head padding and DDDDDLL mask. AUTO.RIA UA-1995 (2023-02-06), ARS Online OU, CC BY 4.0. Used every sixth train block, 6248 normalized crops (4403 identities). Excluded archive test labels and file hashes from val/train and val labels and hashes from train. Vehicle/camera overlap beyond these checks unknown. Best validation epoch 4 of 5, 892/978. Export recovered from best.pt after fixing missing archive PIN import. ONNX 669581 bytes. Frozen OCR test via python -m benchmarks.ua1995 --manifest local/ua1995/pilot/ocr.json returned 2042 of 2088, exact 1863/2088 (89.22%), wrong 179, abstentions 46. Compare v4 0 and CTC 22 exact on same crops. No full-frame detection evaluated. 95 passed, 12 skipped. Next compare full training on validation.
Added train_ua1995_full.cmd for 10 epochs, atomic epoch checkpoints, validation selection, ONNX parity and final test. Verified interruption and resume with temporary dummy tensors only. Full training left to user.

### UA-1995 full training, 2026-12-14
Same AUTO.RIA UA-1995 split and exclusions as pilot. 34372 training crops, 9491 unique labels. Best epoch 8/10 (915/978 validation). Repeated python -m benchmarks.ua1995 --manifest local/ua1995/full/ocr.json matched training log. Exact 1933/2088 (92.58%), 137 wrong and 18 abstentions, 70 more correct than pilot. OCR crops only. Verified SHA256 and ONNX batch inference for both profiles. 96 passed, 12 skipped. Next examine validation errors before further tuning.

### UA-1995 refined OCR
Validation via python -m benchmarks.ua1995_views (978 normalized crops). Exact counts 915 baseline, 920 five views, 928 perspective, 930 adaptive refinement, 958 adaptive plus original crop retry. Selected the last profile on validation. Same frozen weights. Run python -m benchmarks.ua1995 --manifest local/ua1995/full/ocr-refined.json. Same previously evaluated AUTO.RIA test crops, 2026/2088 exact (97.03%), 59 incorrect, 3 abstentions. Additional passes on uncertain inputs, latency not benchmarked. No full-frame evaluation. 97 tests passed, 12 skipped.

### UA-1995 vertical margin retry
Optional trim_vertical with retry_original, same full weights. Validation 963/978 vs 958. Tested via python -m benchmarks.ua1995 --manifest local/ua1995/full/ocr-trimmed.json on the same AUTO.RIA test crops. 2030/2088 exact (97.22%), 55 wrong, 3 abstentions, +4 exact vs refined. No fresh test set or latency measurement. 98 tests passed, 12 skipped. Next evaluate remaining single-character errors on validation.

### UA-1995 glyph voting
Opt-in glyph_vote with trim_vertical and retry_original. Validation 969/978 (99.08%), selected on this split. Repeated AUTO.RIA crop test via python -m benchmarks.ua1995 --manifest local/ua1995/full/ocr-vote.json returned 2085, exact 2036/2088 (97.51%), 49 incorrect and 3 abstentions. Six extra exact reads vs trimmed. Same weights, up to twelve additional views on uncertain crops, latency unmeasured. 99 tests passed, 12 skipped.

### UA-1995 repeated view reuse
Reuse predictions by crop index and pixel rectangle in blocks of 32, discarding each block after voting. Validation retry_original stage only, CPU 2 intra-op threads, 978 crops, same precomputed adaptive outputs, two runs each in ABBA order. Input tensors passed to ONNX 7843 to 5841. Times 1.179/1.192 s before and 0.920/0.886 s after. Maximum absolute probability difference 0. These timings exclude initial OCR and decoding. Full crop test repeated with ocr-vote.json, 2036/2088 exact, 2085 returned. Pilot ensemble did not show a consistent validation advantage. 100 tests passed, 12 skipped. Local changes only.

### Automatic Ukrainian format selection
Run python -m benchmarks.ua_formats with local research weights. AUTO.RIA original single-line test crops. Modern 2025 archive filtered by cached test hashes, 2056 tested, 2051 returned, 1994 correct formats, 1938 exact (94.26%). UA-1995 same 2088 as above, 2082 returned, 2077 correct formats, 2029 exact (97.17%). Total 4071/4144 correct formats and 3967/4144 exact. Rejects counted as misses. Separate from compact frames. Tested both whole-row confidence and prefix margin on these sets, so further evaluation needs new data. Both OCRs run, latency unmeasured. Legacy alone got seven more exact than auto on the old set. 102 tests passed, 12 skipped. Local version only.
Naming and competitor review in docs/naming-and-competitors.md. No rename or release performed.
PlateFox 0.1.0a3 local rename. Canonical platefox package and CLI, legacy platevision aliases, unchanged model cache. Built sdist and wheel. Windows clean .venv-platefox install, pip check, SHA256, inference and old imports verified. 103 passed, 12 skipped. No public migration yet.

## Local Model Hub 0.1.0a4
Five profiles, five distinct ONNX exports, SHA256 verification, local import and offline use, shared cache and CLI. Built wheel/sdist and verified wheel upgrade in .venv-platefox on Windows with OpenCV. Real profile smoke checks in BENCHMARK.md. 108 tests passed, 12 skipped. Public downloads disabled for pending weights. Next confirm weight license, regenerate the catalog, publish approved assets with attribution and verify HTTPS from an empty cache before publishing the package.

## 0.2.0rc1
GitHub branch release/0.2.0-rc1. Fixed cross-platform perspective differences by computing the transform relative to an identical region for Pillow and BGR arrays. Two new edge cases with fractional corners. Locally 110 passed, 12 skipped. Ruff and mypy passed under project settings. Built both archives, verified 7 bundled SHA256 pins and checked clean base install plus upgrade with OpenCV. Synthetic stream, RTSP stall and WOG results in BENCHMARK.md. Stable release blockers include publication rights for the local weights, verification of public downloads, independent camera evaluation and prolonged live testing.
Released v0.2.0rc1 as a GitHub pre-release only. All 25 CI jobs passed on 18e68e47b096c7a8dbcd956f360dce94b50e11e5, including 24 platform/interpreter combinations. Source archive and wheel passed twine check --strict. No PyPI release or public AUTO.RIA weights.

## Low-light detection retry, 2026-12-14
Optional PlateRecognizer(low_light_retry=True): CLAHE copy of dim frames, accept only boxes confirmed by a weak original proposal, NMS in original coordinates. Selected on validation only. WOG balanced 101 to 108/157, accurate 106 to 113/157, 0 false positives; day validation unchanged; dim validation +4/+3 plates and +1 negative frame with FP. Latency about 2 to 2.6x on dim frames. Default unchanged pending fresh night data with negatives. 113 passed, 12 skipped. Copied to local/release-fox uncommitted (113 passed there); root BENCHMARK.md/PROGRESS.md not yet transferred.

## UA format routing and soak harness, 2026-12-14
Optional ua_format_route=(-3, 2): one cheap view per OCR decides the format, both readers only for 5.7% unclear crops. 4144 reused crops: exact 3967 to 3966, format 4071 to 4070, mean latency 24.0 to 13.1 ms. Default unchanged. Added benchmarks/live_soak.py and live_soak.cmd for a bounded 24-hour stream test; verified only on a looped synthetic file. 114 passed, 12 skipped.

## ua-models-v1 license, 2026-12-14
Owner chose CC BY 4.0 for the weights. Rechecked the three archive license.txt files and the training chain (own architectures from random init, AUTO.RIA data only). Catalog regenerated with CC-BY-4.0, SHA256 unchanged, NOTICE.txt and RELEASE_NOTES.md in local/ua-models-v1. benchmarks/hub_release_check.py passes in mirror mode (5 downloads, repair, offline reopen, shared cache). Not published: no gh CLI and no token use; owner runs publish_ua_models.cmd. Do not merge the catalog change before the release assets exist. 114 passed, 12 skipped.
## Release and independent data, 2026-12-14
Published GitHub release ua-models-v1 (5 ONNX, NOTICE.txt, ua-hub.json) with a portable gh 2.107.0 in local/tools (checksum verified). benchmarks.hub_release_check over real HTTPS from an empty cache: 5 downloads, repair 1, offline reopen of 5 profiles, NOTICE 200. GitHub marks it Latest because all other releases are prereleases. Commit 0468714 pushed to release/0.2.0-rc1, PR #1 to main, CI run 49302863027 25/25. Clean venv: PyPI 0.1.0a3 upgraded to the 0.2.0rc1 wheel, pip check clean, ua-auto HTTPS download and doctor OK.
Independent data: no open real UA set with text, boxes and night frames found (Roboflow pages refuse automated reads, Zenodo set is synthetic, HF sets are commercial or NC-ND). benchmarks/commons_ua.py collects freely licensed Wikimedia Commons photos (401 titles) into local/commons-ua with author and license per file; labels must be verified by a person. FastALPR 0.4.0 runs in local/envs/fastalpr (benchmarks/ext_fastalpr.py). Nomeroff Net 4.0.1 imports in local/envs/nomeroff, but upstream supports Linux only and its checkpoints need full pickle loading under torch 2.6+. No WSL or Docker on this machine, so no Nomeroff comparison here; needs a Linux host. Comparison continues with FastALPR.
## API freeze draft and profiling, 2026-12-14
docs/api-stability.md separates the stable API (17 core PlateRecognizer arguments, methods, result fields, profiles, CLI) from experimental research switches and lists 1.0 limitations; tests/unit/test_api_surface.py guards the stable part. Commons download stopped at 49 files on owner request (resumable). Profiling: ua-balanced is ONNX-bound (61%), ua-accurate tail (P95 767 ms, 8/29 frames) is Python/OpenCV retries; no INT8 or Rust work started. 117 passed, 12 skipped.
## ua-accurate retry budget, 2026-12-14
Owner asked to cap ua-accurate retries. retry_views (default 'auto' = 600 views for ua-accurate, None = unbounded) skips whole retry steps once the per-frame budget is spent. Compact dev set exact 212 to 209, local/ua P95 724 to 387 ms and max 789 to 411 ms with 21/29 unchanged. 120 passed, 12 skipped.

## PR #1 merged, 2026-12-14
Owner approved merging without macOS-15 3.12/3.13 (GitHub arm64 runner capacity cancelled them repeatedly). Merge commit 85227fb on main. publish.yml dry run from main (publish=false): build success, publish skipped. Main CI 21/25, remaining macOS-15 jobs cancelled without runner. PyPI 0.2.0 not published.

## PlateFox 0.2.0 released, 2026-12-14
Owner approved. PR #2 (version bump, CHANGELOG) merged as 6b99aee; CI 24/25, macos-15 3.13 cancelled without runner. publish.yml from main with publish=true: build and publish success. PyPI platefox 0.2.0 wheel sha256 365406a5..., sdist 67c45e50...; clean venv install of platefox[opencv]==0.2.0, pip check clean, doctor ua-auto and default OK. Tag v0.2.0 and GitHub Release (Latest) carry the same files as PyPI. Without the opencv extra, UA profiles raise the documented ImportError.

## UA format prior, 2026-12-14
Owner asked to improve accuracy beyond the plan. Largest crop-level loss was modern plates read as UA-1995. New bundled selector (models/ua_format_prior.json) fitted on val, default for ua-auto: test full text 3967 to 3995/4144, format 4071 to 4098, wrong 166 to 130. OCR-gated weak detections measured on val (+14/211), not implemented. Remaining errors mostly need retraining (not started).

## OCR v6 hard-example fine-tune, 2026-12-14
Owner ran train_cnn_v6.cmd (about 10 min). Val five-view 1847 to 1848/1914, test 1966 to 1969: no meaningful gain, v4 retained, defaults unchanged. UA-1995 equivalent not prepared.

## Val error review, 2026-12-14
Label noise is small. Rectification truncation by thin vertical bars is real but rare; bridging fix gave no test gain and was reverted. Remaining errors are mostly readable crops misread by the model or unreadable crops.

## Commons labels, 2026-12-14
Review page focus bug fixed. 40 files labeled; mostly plate specimens, so no road accuracy claim. OCR on labeled boxes 17/22 standard formats. Independent road data still missing.

## Close-up OCR fallback, 2026-12-14
Empty frames shaped like a plate are read whole (closeup_ocr=True). Val crops 0 to 484/500 exact, 1 false read on 4488 non-plate strips, Commons exact 0 to 17/35. 123 passed, 12 skipped.

## PlateFox 0.2.1 released, 2026-12-15
Owner approved. PR #6 merged as 2051397 (CI 23/25, two macos-15 jobs cancelled without runner). publish.yml build and publish success. PyPI files match GitHub Release v0.2.1 (Latest). Clean venv platefox[opencv]==0.2.1: pip check clean, doctor OK, close-up PNG read as AA0040EA.

## Weak boxes with confident OCR, 2026-12-15
Done: weak_box_ocr (experimental, off by default after a road-frame check) keeps detector boxes scored 0.3-0.4 when OCR confidence >= 0.95; benchmarks/weak_boxes.py; tests/unit/test_weak_boxes.py; docs in 3 languages, CHANGELOG Unreleased.
Measured: val ua-balanced 766 -> 780/1501, ua-accurate 1018 -> 1027, +1 false box each; WOG once 32 -> 33 and 34 -> 35, no false boxes. Details in BENCHMARK.md.
Planned: PR to main; no release without owner decision.