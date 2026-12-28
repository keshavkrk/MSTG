# V5.1 C risk certification

**27 December 2026 · Dataset release and training NO-GO.** The fixed production split and all raw views passed structural checks. The review queue contains 691 decisions. See the [owner and RDEV guide](../PRODUCTION_PREPROCESSING.md) for the exact commands. The private audit directory is `reports/preprocessing_production/risk/fc72166e4180c550`. Earlier private reports describe historical states. Use the live reviewer after recording new actions.

## Decision counts

| State | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| human_approved | 137 | 0 | 0 | 137 |
| auto_validated | 1,583 | 207 | 214 | 2,004 |
| manual_review_required | 542 | 75 | 68 | 685 |
| excluded | 6 | 0 | 0 | 6 |
| Views | 2,268 | 282 | 282 | 2,832 |

Of the 908 outstanding target warnings at intake, 508 passed the corroboration rules, 394 still need inspection and six are exclusions. Another 291 views outside that list need decisions, including the pending pilot edit and views with framing, image quality or reference risks. Additional inspection of bottom-edge source truncation accounts for 14 cases added after the first audit. Among automatic validations, 485 had low primary confidence and 538 were at 60° or 75°. These sets overlap.

| Primary reason | Count | What needs a human decision |
|---|---:|---|
| owner_exclusion | 6 | An explicit exclusion stands until the owner approves a corrected crop and reverses it. |
| pending_pilot_edit | 1 | The edited 75° square was saved without approval. |
| ambiguous_target | 14 | Competing detections or weak camera support require target selection. |
| source_truncation | 14 | The bottom of a short frontal box touches the source edge. Check the lips and chin. |
| tight_margin | 53 | A visible box edge has less than 2.5% internal margin. Check glasses and facial edges. |
| no_detection | 9 | Neither neural detector found a target. Verify the tentative preview against the source. |
| background_or_extent | 304 | A small box, inconsistent box sizes or extra space below the face suggests background intrusion. |
| blur | 61 | Image sharpness falls below the frozen threshold. Check whether facial detail remains usable. |
| cross_angle_outlier | 116 | The camera prediction lacks a reliable reference or exceeds a position or scale tolerance. |
| detector_disagreement | 19 | The two boxes overlap too little to establish a safe common extent. |
| extent_disagreement | 51 | At steep pitch the top edges disagree by over 8% of the crop side. |
| off_center | 1 | The square lies unusually far from the expected camera framing. |
| single_detector | 10 | Only one neural detector found a face. The other could not corroborate it. |
| unstable_target | 19 | The original proposal is tentative or has a position, scale or patch warning. |
| weak_pair | 13 | Both detectors scored below 0.85. No strong corroborating detection is available. |

Each case appears once by primary reason. The CSV retains the overlapping checks. Nine cases where a detector rectangle extends outside the proposed crop are all in the manual queue. A box crossing a boundary is a risk indicator. The original and preview are required to judge whether visible tissue was cut. The data supplies no independent anatomical masks or identity labels for detector candidates.

## Pilot evidence

The original log contained 456 actions. The new procedure replays the 137 matching approvals from that pilot directly, keeps the 358 non-approval actions in the full log, preserves all 69 manual selections (59 changed squares), and verifies all 144 rendered crops against the original decisions. Proposals and pilot edits are stored independently. A human override of a prior decision remains traceable through the separate append-only event history.

| Pilot sheet and group | Angles | Assessment |
|---|---|---|
| 12 · 130 | 45°, 60° | Tighter squares reduce dark clothing below the face. Check glasses rims and lower edge. |
| 13 · 133 | 75° | The pending saved edit is [306, 137, 139]. The optional [302, 144, 150] gives more lower-face coverage. The owner may also approve the saved edit. |
| 14 · 172 | 45°, 60°, 75° | Tighter framing reduces clothing. At 75° the detectors disagree considerably. Check the nose, visible lower face and glasses before accepting. |
| 17 · 312 | 75° | Reducing the collar area appears feasible. Check the chin against the original and distinguish hair occlusion. |

All six exclusions have candidate corrections. None has been reversed. No whole subject has been removed. Keeping any exclusion blocks this fixed profile. Losing all three subjects would leave 375/47/47 and cost 15 adjacent pairs and 45 recursive targets. There is no reshuffling or backfill.

### Calibration on original pilot proposals

| Owner outcome | Would pass | Flagged |
|---|---:|---:|
| Approved unchanged | 63 | 16 |
| Approved after different coordinates | 41 | 17 |
| Excluded | 0 | 6 |
| Edited and pending | 0 | 1 |

These are in-sample comparisons on a deliberately challenging 24-subject training panel. The 41 edited proposals that would pass show that safe box geometry does not capture the owner's exact trim preferences. The policy preserves the saved squares. All exclusions were detected in this panel, which cannot establish the false-acceptance rate elsewhere. The owner should spot-check the automatic strata before authorizing release.

## Frozen geometry and decision rules

Configuration C, its placement and RGB renderer remain unchanged. The quality policy is `v5.1-C-risk-2`. Thresholds below are conservative project choices. Camera offsets are fitted only from approved training pilot pairs. No face embeddings, recognition scores, inferred identities or landmark scores are used.

1. For the 640×480 camera setup, estimate median differences in center and ratios of maximum box side relative to 15° and 30°. Use at least eight approved pairs per angle and reference. Each reference must have one detection from each neural model, intersection over union of at least 0.65 and one score of at least 0.85. The ordinary consistency check needs at least one other reliable reference. Each available residual must be within 85 horizontal and 160 vertical pixels and a scale ratio of 0.64–1.55 after camera correction.
2. For a multi-target frontal, pair SCRFD and RetinaFace boxes at overlap ≥0.60. Retain just a unique plausible pair. Automatic selection additionally needs both other views, horizontal and vertical residuals within 50 and 78 pixels, scale ratio 0.75–1.35, overlap ≥0.75, both scores ≥0.60 and one ≥0.90. A competitor consistent with the references or overlapping the resulting square blocks selection. Apply the unchanged C placement to the matched boxes. Other ambiguous views, single-detector hits and double misses require inspection.
3. Automatic coverage requires both visible boxes inside the square. Interior margins below 2.5%, padding, implausible size or position, blur, original instability, and weak or inconsistent detections require inspection. Measure occupancy as detector area divided by square area. Flag either below 39%, minimum below 78% of maximum, or a lower gap above 9.5% of side. From 45° flag top-edge disagreement above 8% of side. A frontal rectangle ending within two pixels of the source bottom with height below 1.15 times width requires a source-loss decision. This cutoff reflects the short boxes seen in the pilot. Lesser edge contact is recorded separately. Extreme pitch indicates possible natural occlusion. Actual occlusion and crop-induced facial loss require visual evidence.
4. Of 30 missing frontal squares, all received recommendations. Twelve recommendations differ from at least one detector's first-ranked box. Twenty-three passed. The remaining groups are 1, 6, 111, 175, 215, 297 and 423. Four have target uncertainty, one a tight margin and two possible source truncation. The seven recommendations are stored separately with no selected crop or approval.
5. Sample one record per observed angle, state, detector-source combination and reason or observation by seeded hash order, then deduplicate. The resulting 102 views cover all angles, 94 with both detector sources, four RetinaFace-only, two SCRFD-only and two with neither. This sample supports quality inspection and does not grant approval.

## Integrity and certification

All original source hashes match, with 472 complete six-angle sequences, zero missing or corrupt originals, zero detected split conflicts, and a match to the original seed-42 membership. The audit rechecked pixels and PNG hashes for all 2,832 RGB 256×256 previews, including seven recommendation-only previews. No duplicated decoded images were found. There are 2,825 recorded squares, including exclusions and pending views. The release manifest is unavailable until the owner resolves the queue, validates and separately authorizes the digest.

The release verifier replays the pinned plans, pilot evidence, full import and owner decisions. It recomputes automatic decisions and compares status, crop, approval, policy and evidence with the manifest. Automatic rows have no human approval coordinates. The manifest digest must be supplied independently. A changed source snapshot or software revision requires reconciliation. File integrity cannot authenticate the human entering a decision. All seven production profiles and nine generator phases resolve to qco_v1, Eq. 5 FGDB, 256 and 378/47/47. The estimator phase uses no generator. Evaluation requires a matching release. Inference checks checkpoint metadata and relies on operator provenance for externally prepared RGB squares.

| Artifact | SHA-256 or canonical fingerprint |
|---|---|
| Configuration C | 69e0fb7a4075cb0a614e34a375aae0d332e266545aeae691c1050d008b6afed5 |
| Private audit snapshot | fc72166e4180c55065816ec38c057454e7ca84cf32d6eb6c12a7999f61bb180c |
| Candidate CSV | dc716a268f739609cc966ad7cca86919725923c64b94e05873074ac97d0a1b87 |
| Pilot log | 8fa2780a242dd0561df1b05491fba47b31fe073c1303061bcb4df76de8343d5a |
| Preprocessing source | 4010dad9f72753ea460481cbf31084150d104467fbdbf5b1c4ac25c8bd5c44e9 |
| MSTG source | 635b270238f90f7ff60bfb9be364ef9ba25d575d9b4f83d86d17ce4e2ae4a5cb |

## Execution record

The local detector environment used Python 3.12.14 and the existing CPU detector cache. The complete regression run used Python 3.11.9 with the previously provisioned isolated torch 2.7.1+cpu and torchvision 0.22.1+cpu packages. The first focused test run identified an overlapping synthetic distractor and an export replay comparison between structured and serialized rows. The revised test covers both disjoint and overlapping distractors. Export compares structured rows before publication.

~~~powershell
.\.venv\Scripts\python.exe -c "import sys;sys.path.insert(0,'.pytest_cache/gan_cpu311');import torch,torchvision,pytest;print(sys.version,torch.__version__,torchvision.__version__,flush=True);sys.exit(pytest.main(sys.argv[1:]))" -q --tb=short preprocessing/tests tests
~~~

**152 passed, 0 failed, 0 skipped in 185.10 seconds, exit 0.** Synthetic tests include release reproducibility, owner log integrity, exclusion reversal protection, mandatory checks, rejection of tampered metadata and checkpoint guards. The real audit exited 0. Validation and export each exited 1 as required. No owner actions were written. A hidden Tk smoke test exercised exception cards, correction invalidation and unticked selections. All nine guide blocks parsed locally. Ruff and git diff --check passed. Hashes remained unchanged for 2,832 raw inputs, 6,506 earlier output files, five feature weights, two detector models and the earlier 2,802 previews. No GAN training, transfer, commit or push occurred. RDEV execution, certified real-data loading and learning quality remain unverified.
