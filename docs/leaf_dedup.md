# Leaf dataset: moving near-duplicates from val/test back to train

Status: done once on 2026-10-26. The threshold rests on visual checks by Claude, not on an agronomy expert.

## Problem
`Leaf/dataset_split` was split randomly **per image**. The `img_XXXX` numbering follows capture order inside each session. Several consecutive photos are the same frond taken from different angles, so siblings ended up in train and in val/test.
- Of the val/test images, 72.5% have a same-class, same-resolution train image at id ±1, and 97% within ±5.
- Exact duplicates (SHA-256): none. Perceptual hash (dhash) cannot separate these close-up photos.

## Rule
Two images are linked when all of these hold:
- same class
- same resolution (a stand-in for the capture device)
- capture ids differ by at most `window = 3`
- DINOv2-base CLS cosine similarity is at least `thr = 0.87`

Linked images are grouped transitively. A group that touches train moves entirely to train. A group made only of val and test images goes to its majority split.

Why we don't use similarity alone: across the whole dataset, DINOv2 similarity is high for every coconut-leaf close-up. Median similarity is 0.76 between photos from different devices that are hundreds of ids apart. In a visual check of 40 val/test images, the single most similar train image was the true sibling in only 9 of 40 cases.

## Calibration (visual check of 40 random val/test images)
The 40 images were labelled as clear twin (9), likely same frond (13), or different/unsure (18).

| window, thr | val/test moved | twins caught (clear + likely) | different/unsure moved |
|---|---|---|---|
| 2, 0.90 | 205 | 10/22 | 2/18 |
| **3, 0.87 (used)** | 336 | 17/22 | 5/18 |
| 3, 0.80 | 480 | 20/22 | 12/18 |

Check on the real output: of 20 random moved images, about 18–19 are the same frond or scene as their linked train image.

## Result (`Leaf/dataset_split_dedup`, hardlinks, source untouched)
| split | healthy | diseased |
|---|---|---|
| train | 975 → 1117 | 1318 → 1517 |
| val | 122 → 51 | 165 → 74 |
| test | 122 → 51 | 165 → 57 |

The rule moved val→train 161, test→train 175 and test→val 3. A manual review then moved 5 more images to train (`--force-train`, column `reason=manual` in the report): `img_2037`, `img_3533`, `img_0141`, `img_2967` and `img_0882`. None of them pulled any other image along with it.

## Known limitations
- Some leakage remains. In the 40-image sample, 5 of the 18 images that stayed in val/test still appear to share a frond or tree with a train image (about 28%, wide uncertainty).
- Test now has 109 images, so accuracy and F1 estimates have wide confidence intervals.
- The rule cannot detect the same tree photographed by a different phone, or in a different session.

## Reproduce
```
python scripts/leaf_embed_dinov2.py --src Leaf/dataset_split --out outputs/leaf_dedup/emb_dinov2_base
python scripts/leaf_near_dup_to_train.py --src Leaf/dataset_split --dst Leaf/dataset_split_dedup --emb outputs/leaf_dedup/emb_dinov2_base \
    --force-train img_2037.jpg img_3533.jpg img_0141.jpg img_2967.jpg img_0882.jpg
python tests/test_leaf_near_dup_to_train.py -v
```
