# Leaf dataset: re-splitting by capture-session group

Status: done on 2026-10-26, output in `Leaf/dataset_split_grouped`. The rule was checked visually by Claude, not by an agronomy expert.

## Why re-split
`Leaf/dataset_split_dedup` only moved leaking val/test images into train. It left val at 125 images and test at 108, and some leakage remained. Here every image is split again from scratch, **by group**, so all photos from one capture session stay in the same split.

## Grouping rule (`scripts/leaf_group_split.py`)
Two images go into the same group when they share a **resolution**, which stands in for the capture device, and one of these holds:
- their capture ids differ by at most 3, whatever their **class**, so healthy and diseased fronds shot in the same session or at the same tree stay together;
- their ids differ by at most 10 **and** their DINOv2-base similarity is at least 0.87. This catches a tree or frond photographed again after a few photos were rejected. Before this rule, a visual check found about 10 of 29 boundary pairs at a gap of 4–10 that looked like the same tree or the same spot.

Links are chained transitively, which gives 87 groups (the largest has 384 images).

## Assigning groups to splits
- Every group goes to exactly one split.
- Groups with more than 120 images always go to train, so that val and test are each made of many sessions.
- A seeded random greedy search (seed 42, 20,000 trials) puts the other groups into val and test. It first matches the 80/10/10 ratio for each class, then tries to match the device mix.

## Result
| split | healthy | diseased | total | groups |
|---|---|---|---|---|
| train | 975 | 1318 | 2293 | 41 |
| val | 122 | 165 | 287 | 26 |
| test | 122 | 165 | 287 | 20 |

### Leakage check (DINOv2, independent of the split script)
| Measure on val/test | original split | dedup | **grouped** |
|---|---|---|---|
| val/test images with a same-device image in another split at id ±1 | 91% | 87% | **0%** |
| … at id ±3 | 99% | 98% | **0%** |
| … at id ±10 | 99% | 98% | **13%** |
| same-class train image within ±10 ids and similarity ≥ 0.87 | 69% | 29% | **0%** |
| … with similarity ≥ 0.80 | 92% | 82% | **1%** |
| twin pairs from the 22 visually confirmed ones that end up in different splits | 22/22 | 0/22 | **0/22** |

The 7 remaining pairs with similarity ≥ 0.80 were checked visually. All 7 look like different fronds with different backgrounds; `img_2305` vs `img_2297` is uncertain.

## Independent audit (`scripts/leaf_leakage_audit.py`, 2026-10-26): leakage found that the rule misses
- No exact duplicates (SHA-256), and no image appears in two splits.
- Overall, the most similar train image to each val/test image is about as similar (median 0.91) as the control, which compares train images with train images from other capture runs (median 0.92). In the original split, val/test were clearly closer to train (median 0.93).
- **But a "copy" structure exists that the grouping rule cannot see.** An image set at ids ~100–770 appears again at **+~755** and **+~1510**: a nearly identical frond and scene, with a slightly different angle and a different SHA. Examples: `img_0235` / `img_0993` / `img_1757`, and `img_0532` / `img_1291` / `img_2032`.
- Val/test images with a same-device train image at offset ~755/~1510:
  - similarity ≥ 0.93: 49/574, against 15 at a control offset (~420/~1118);
  - similarity ≥ 0.95: 27/574, against 2 at the control offset.

  That gives an **estimated ~25–70 val/test images (4–12%) that still leak**. This is an estimate and has not been checked image by image.
- **Labels conflict between copies.** Among the 317 strongest matched pairs across the whole dataset, 94 pairs have different labels: the same frond is labelled healthy in one place and diseased in another (e.g. `img_1792` diseased vs `img_1031` healthy).
- Origin of the copies (checked 2026-10-26; the friend's `mapping.csv` was permanently deleted):
  - Every image has had its EXIF removed: no capture time, camera or GPS. All images share one JPEG quantisation table, so they were re-encoded by the same tool. The timestamps inside the zip only show when files were written (ids 1–1102 on 2026-10-14, ids 1106–4090 on 2026-10-25), not when they were captured.
  - The id range 1–2273 is **three blocks with the same structure**: 1–758, 759–1516 and 1517–2273. Each block contains a run of 3264×1840 images (about 145 ids) followed by a run of 4032×3024 images (about 610 ids).
  - The copies are **not the same file**. Pixel correlation (96×72 grey, also tried flipped and rotated 180°) stays low (median about 0.15 at DINO similarity ≥ 0.95). Visually, they are the same frond and background with slightly different framing (`copies_check.jpg` in the scratchpad).
  - So these are **separate shots of the same fronds**. Deduplicating them is not appropriate; they must be grouped into the same split.
- Dry run with copy links, so no files written (block alignment by isotonic regression, same resolution, aligned position ±15, DINO ≥ 0.95):
  - the triple region collapses into groups of 1087, 353 and 346 images, which go to train;
  - 80/10/10 is still feasible (class error 0.6), with val and test drawn mostly from ids ≥ 2274;
  - val/test images whose most similar same-device train image has similarity ≥ 0.95: val 1, test 5.
- Images outside the triple region (ids ≥ 2274) show no repeated block structure: the id offsets of their far matches are spread across 0–200, with no sharp peak.
- Linking by DINO similarity alone, at any id distance (≥ 0.95 or ≥ 0.93), does **not** work. Similar-looking but different fronds chain together into a group of 1781–1882 images, and test ends up skewed by device or as small as 97 images.

## Known limitations
- **Device mix is not even.** For example, 12000×9000 images are 14% of test but 2% of train, and 3264×1840 images are 0% of test. Large single-device sessions have to stay whole, so exact matching is not possible. Report results per device.
- The rule cannot detect the same tree photographed by a **different phone** or in a **different session** far apart in the numbering.
- The capture location (Bến Tre / Hóc Môn / Vinhomes) is not known, so the split is not grouped by location. The friend's `mapping.csv` would recover it.
- Test is drawn from only 20 groups, so the confidence interval on metrics is wide. Results may change considerably with a different seed. This is CHƯA KIỂM CHỨNG (not yet verified).
- The images are **hardlinks** shared with `dataset_split` and `dataset_split_dedup`. Never edit image bytes in place.

## Reproduce
```
python scripts/leaf_group_split.py --src Leaf/dataset_split_dedup --dst Leaf/dataset_split_grouped \
    --emb outputs/leaf_dedup/emb_dinov2_base
python scripts/leaf_group_split.py --src Leaf/dataset_split_dedup --dst Leaf/dataset_split_grouped \
    --emb outputs/leaf_dedup/emb_dinov2_base --verify-only
python tests/test_leaf_group_split.py -v
```
The embeddings come from `scripts/leaf_embed_dinov2.py` (see `docs/leaf_dedup.md`).

Review folder for the flagged pairs: 184 side-by-side montages plus `danh_sach.csv` with columns for the reviewer to fill in. It was generated on 2026-10-26 with this command:
```
python scripts/leaf_review_export.py --data Leaf/dataset_split_grouped --emb outputs/leaf_dedup/emb_dinov2_base \
    --audit-pairs outputs/leaf_audit/grouped_top_pairs.csv --out outputs/leaf_review --thr 0.94
```
The threshold is 0.94 and not 0.93 because, in a 6-montage spot check, pairs at about 0.93 were clearly different fronds.

The flagged pairs are then grouped into clusters, and each image is matched against both split reports:
```
python scripts/leaf_review_clusters.py --review outputs/leaf_review/danh_sach.csv \
    --orig-report Leaf/dataset_split/split_report.csv --grouped-report Leaf/dataset_split_grouped/split_report_grouped.csv
```
Output: 248 images in 161 clusters. 107 clusters have conflicting labels, and the remaining 54 are leakage only. Connected components larger than 4 images come from chains through different fronds, so they are split back into pairs.
