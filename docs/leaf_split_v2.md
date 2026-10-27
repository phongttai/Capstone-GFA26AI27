# Leaf dataset v2: review applied, then re-split

Status: done on 2026-10-26. `Leaf/dataset_split_v2` was confirmed first. **The official split is now `Leaf/dataset_split_v2_1` (see the last section).** The user also confirmed the typo readings and the cluster 12 interpretation as correct.
- `Leaf/dataset_reviewed`: labels as decided in the manual review.
- `Leaf/dataset_split_v2`: the train/val/test split built from it.

Both folders are made of hardlinks to `Leaf/dataset_split`, which is unchanged. **Never edit image bytes in place.**

## 1. Manual review applied (`scripts/leaf_apply_review.py`)
Input:
- `outputs/Workbook1.xlsx`: the user's decision for each of the 161 clusters;
- `outputs/leaf_review/cum_tong_hop.csv`;
- the source dataset `Leaf/dataset_split`.

Decision rules for one cluster:

| Decision | Effect |
|---|---|
| blank | keep every image, labels unchanged |
| `healthy` / `diseased` | keep every image, all relabelled to that class |
| `bo` | delete every image |
| `class/number` | keep only the numbered image(s) with that label, delete the other members |

An image can sit in several clusters. Its outcome follows this precedence:
1. selected by number;
2. otherwise delete;
3. otherwise class relabel;
4. otherwise keep.

Contradicting class decisions mean the image is excluded and the label is left to the user. Every touched image is listed with its instructions in `Leaf/dataset_reviewed/review_decisions.csv`.

Result:
- 248 reviewed images:
  - keep 120;
  - **relabel 54** (39 healthy→diseased, 15 diseased→healthy);
  - **delete 72**;
  - **exclude 2**: `img_2143` (cluster 46 says diseased, cluster 84 says healthy) and `img_2193` (cluster 18 says diseased, cluster 58 says healthy).
- 30 images had conflicting instructions that the precedence resolved. They are marked in the `conflict` column. Two examples:
  - `img_0206`: six clusters say diseased, two say `bo`, so it is deleted.
  - `img_1685`: cluster 158 selects it as healthy, which overrides cluster 30 (diseased) and clusters 130/131 (`bo`).
- Typos read automatically, matched to the cluster member at edit distance 1, confirmed by the user:
  - cluster 108 `0091` → `img_0991`
  - cluster 111 `0995` → `img_0993`
  - cluster 119 `0179` → `img_0197`
  - cluster 120 `0370` → `img_0307`
  - `diseaed` → diseased
- Cluster 12 `diseaed/0734,healthy`: `img_0734` is kept as diseased, `img_1497` and `img_1504` (healthy) are kept, and `img_2260` is deleted (confirmed by the user).
- Dataset size: 2867 → **2793 images** (healthy 1152, diseased 1641).
- 10 kept pairs still carry different labels, because their clusters were left blank. They are all in train, so this is label noise, not leakage. Examples: `img_0734`/`img_1497`, `img_0667`/`img_2172`, `img_1069`/`img_1685`.

## 2. Split rules (`scripts/leaf_group_split.py`)
Two images are in the same group when they have the same resolution and any of the following holds:
- ids differ by at most 3;
- ids differ by at most 10 **and** similarity is at least 0.87;
- **new:** ids differ by at most 100 **and** similarity is at least 0.95. This catches a frond shot again later in the same session; `img_2291`/`img_2333` were visually the same frond.
- **new copy links:** the blocks 1–758, 759–1516 and 1517–2273 are aligned by isotonic regression. Images whose aligned positions are within 15 and whose similarity is at least 0.90 are linked.

Settings: groups larger than 120 images go to train; seed 42; 20,000 trials.

Result: 71 groups. The triple region collapses into one group of 1380 images, plus the 3264×1840 group, and both are in train.

| split | healthy | diseased | total | groups | device mix |
|---|---|---|---|---|---|
| train | 922 | 1313 | 2235 | 12 | 4032×3024 69%, 3264×1840 18%, 1920×1080 8% |
| val | 115 | 164 | 279 | 42 | 4000×3000 43%, 4032×3024 43%, other 8% |
| test | 115 | 164 | 279 | 17 | 4032×3024 59%, 1920×1080 15%, 4000×3000 15%, 12000×9000 9% |

`VERIFY OK`: every image appears once, bytes are unchanged, no group spans two splits, and the links recomputed from disk (including copy links) cross no splits.

## 3. Independent leakage audit (`scripts/leaf_leakage_audit.py`, plus extra checks)
| Measure on val/test | original | grouped (v1) | **v2** |
|---|---|---|---|
| same-device image in another split at id ±1 / ±3 | 91% / 99% | 0% / 0% | **0% / 0%** |
| … at id ±10 | 99% | 13% | **12%** (visually different fronds, similarity < 0.87) |
| median top-1 same-class similarity to train (val / test) | 0.929 / 0.930 | 0.912 / 0.911 | **0.907 / 0.901** (control 0.924) |
| images with a train image at similarity ≥ 0.95 (val / test) | 50 / 58 | 13 / 28 | **6 / 3** |
| same-device image in another split, 11–100 ids apart, similarity ≥ 0.95 | — | — | **0** |
| reviewed pairs (both kept) that sit in different splits | — | — | **0 / 79** |
| val/test images inside the triple region | — | — | 5 (none linked to a copy at similarity ≥ 0.90) |
| exact duplicates (SHA-256) | 0 | 0 | 0 |

Visual check of the remaining pairs at similarity ≥ 0.93:
- The 9 pairs at ≥ 0.95 are other devices, thousands of ids apart, and show different fronds and backgrounds.
- The 6 same-device pairs at 0.93–0.95, 11–100 ids apart, look like different fronds.
- **Uncertain:** `val/healthy/img_1785` vs `train/healthy/img_1917` (similarity 0.948).

## Limitations
- "No leakage" means no leakage that these tests can measure. It is not a proof:
  - cross-device repeats of the same tree cannot be detected;
  - the capture location is unknown.
- Val/test contain no 3264×1840 images, and their device mix differs from train. Report metrics per device.
- Test comes from 17 groups (the largest has 70 images), so confidence intervals are wide.
- The review decisions are the user's. The typo readings and the cluster 12 interpretation were confirmed on 2026-10-26.

## Reproduce
```
python scripts/leaf_apply_review.py --workbook outputs/Workbook1.xlsx --clusters outputs/leaf_review/cum_tong_hop.csv \
    --src Leaf/dataset_split --emb outputs/leaf_dedup/emb_dinov2_base --dst Leaf/dataset_reviewed
python scripts/leaf_group_split.py --src Leaf/dataset_reviewed --dst Leaf/dataset_split_v2 \
    --emb Leaf/dataset_reviewed/emb_dinov2_base --far-window 100 --far-thr 0.95 \
    --copy-blocks 1-758,759-1516,1517-2273 --copy-thr 0.90 --max-eval-group 120
python scripts/leaf_leakage_audit.py --data Leaf/dataset_split_v2 --emb Leaf/dataset_reviewed/emb_dinov2_base --out outputs/leaf_audit/v2
python tests/test_leaf_group_split.py -v; python tests/test_leaf_apply_review.py -v; python tests/test_leaf_near_dup_to_train.py -v
```

## v2.1 (2026-10-26): follow-up decisions, now the official split
The user made decisions on the three items that were still open:
- `img_2143`: `img_0667`, `img_2143` and `img_1387` are three different fronds, so `img_2143` keeps its original label, **healthy**.
- `img_2193`: same frond as `img_1439`, so it is **diseased** and goes to train.
- `img_1785` and `img_1786` (val): possibly the same frond as `img_1917` (train), so they move to **train**.

These are recorded in `outputs/leaf_review/overrides.csv` and applied with `--overrides`. The split is updated incrementally with `--keep-split` (each group keeps its v2 split), so nothing else moves.

| split | healthy | diseased | total |
|---|---|---|---|
| train | 925 | 1314 | 2239 |
| val | 113 | 164 | 277 |
| test | 115 | 164 | 279 |

Compared with v2: 2 images were added (`img_2143`, `img_2193`), both landing in train inside the group of 1382 images. 2 images moved from val to train (`img_1785`, `img_1786`). All other images keep their split and class.

Checks:
- `VERIFY OK`.
- Audit: no exact duplicates; 0% same-device neighbours at id ±1/±3.
- Same-device images 11–100 ids apart at similarity ≥ 0.95: 0.
- Images with a train image at similarity ≥ 0.95: val 6, test 3. These are the same cross-device pairs as in v2, which were visually different fronds.
- Reviewed pairs that sit in different splits: 0 of 83.

```
python scripts/leaf_apply_review.py --workbook outputs/Workbook1.xlsx --clusters outputs/leaf_review/cum_tong_hop.csv \
    --src Leaf/dataset_split --emb outputs/leaf_dedup/emb_dinov2_base --overrides outputs/leaf_review/overrides.csv \
    --dst Leaf/dataset_reviewed_v2_1
python scripts/leaf_group_split.py --src Leaf/dataset_reviewed_v2_1 --dst Leaf/dataset_split_v2_1 \
    --emb Leaf/dataset_reviewed_v2_1/emb_dinov2_base --far-window 100 --far-thr 0.95 \
    --copy-blocks 1-758,759-1516,1517-2273 --copy-thr 0.90 --max-eval-group 120 \
    --keep-split Leaf/dataset_split_v2/split_report_grouped.csv --force-train img_1785.jpg
python scripts/leaf_leakage_audit.py --data Leaf/dataset_split_v2_1 --emb Leaf/dataset_reviewed_v2_1/emb_dinov2_base --out outputs/leaf_audit/v2_1
```
