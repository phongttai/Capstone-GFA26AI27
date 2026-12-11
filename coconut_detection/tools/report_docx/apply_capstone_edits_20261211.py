"""Áp danh sách sửa 11/12 (docs/danh_sach_sua_Capstone_Report_20261211.docx) vào file nguồn Capstone report.

Vào: document.xml đã giải nén + merge_runs (thư mục unpacked/), ảnh mới ở outputs/final_protocol_v6/comparison_yoloprep/.
Ra : ghi đè unpacked/word/document.xml và ảnh trong unpacked/word/media/. Đóng gói + cập nhật mục lục làm ở bước sau.
Chạy: python apply_capstone_edits_20261211.py <unpacked_dir>
Mỗi thao tác tìm đoạn theo nội dung (phải duy nhất, bỏ qua dòng mục lục) và báo lỗi nếu không thấy.
"""
import re
import struct
import sys
from pathlib import Path
from xml.sax.saxutils import escape

FIG = Path(__file__).resolve().parents[2] / "outputs" / "final_protocol_v6" / "comparison_yoloprep"
U = Path(sys.argv[1])
DOC = U / "word" / "document.xml"
x = DOC.read_text(encoding="utf-8")
LOG = []

PARA = re.compile(r"<w:p[ >].*?</w:p>", re.S)
TEXT = re.compile(r"<w:t(?: [^>]*)?>([^<]*)</w:t>")


def ptext(p):
    return "".join(TEXT.findall(p))


def find(needle, style_not="TOC"):
    hits = [m for m in PARA.finditer(x) if needle in ptext(m.group(0)).replace(" ", " ")
            and f'w:val="{style_not}' not in m.group(0)[:400]]
    assert len(hits) == 1, (needle, len(hits))
    return hits[0].start(), hits[0].end()


def ppr(p):
    m = re.search(r"<w:pPr>.*?</w:pPr>", p, re.S)
    return m.group(0) if m else ""


def runs_xml(segs, base=""):
    out = []
    for t, b in segs:
        rpr = base + ("<w:b/><w:bCs/>" if b else "")
        out.append(f'<w:r>{"<w:rPr>" + rpr + "</w:rPr>" if rpr else ""}<w:t xml:space="preserve">{escape(t)}</w:t></w:r>')
    return "".join(out)


def segs(s):
    """'**bold** rest' -> [(text, bold)]"""
    return [(p[2:-2], True) if p.startswith("**") else (p, False) for p in re.split(r"(\*\*[^*]+\*\*)", s) if p]


def rebuild(needle, text):
    global x
    s, e = find(needle)
    p = x[s:e]
    head = p[: p.find(">") + 1]
    marks = "".join(re.findall(r"<w:bookmark(?:Start|End)[^>]*/>", p))
    x = x[:s] + head + ppr(p) + marks + runs_xml(segs(text)) + "</w:p>" + x[e:]
    LOG.append(("rebuild", needle[:50]))


def sub(needle, old, new):
    global x
    s, e = find(needle)
    p = x[s:e]
    pat = re.compile("(?: |\xa0)".join(re.escape(escape(w)) for w in old.split(" ")))
    assert len(pat.findall(p)) == 1, (needle, old)
    x = x[:s] + pat.sub(lambda m: escape(new), p) + x[e:]
    LOG.append(("sub", old[:50]))


def cut_after(needle, marker, tail):
    """Cắt đoạn từ marker tới hết đoạn, thay bằng tail (giữ định dạng run chứa marker)."""
    global x
    s, e = find(needle)
    p = x[s:e]
    rs = list(re.finditer(r"<w:r>.*?</w:r>", p, re.S))
    k = next(i for i, r in enumerate(rs) if marker in ptext(r.group(0)))
    r = rs[k].group(0)
    t = TEXT.search(r)
    new_t = escape(ptext(r)[: ptext(r).find(marker)] + tail)
    r2 = r[: t.start()] + f'<w:t xml:space="preserve">{new_t}</w:t>' + r[t.end():]
    p2 = p[: rs[k].start()] + r2 + p[rs[-1].end():]
    x = x[:s] + p2 + x[e:]
    LOG.append(("cut_after", marker[:50]))


def new_para(like_needle, text, style=None):
    s, e = find(like_needle)
    pp = ppr(x[s:e])
    if style:
        pp = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>'
    return "<w:p>" + pp + runs_xml(segs(text)) + "</w:p>"


def insert_after(needle, xml):
    global x
    s, e = find(needle)
    x = x[:e] + xml + x[e:]
    LOG.append(("insert_after", needle[:50]))


def delete(needle):
    global x
    s, e = find(needle)
    x = x[:s] + x[e:]
    LOG.append(("delete", needle[:50]))


# ---------- tables ----------
def table_after(caption):
    s, e = find(caption, style_not="TOC")
    t = x.find("<w:tbl>", e)
    assert 0 <= t - e < 50, caption
    return t, x.find("</w:tbl>", t) + 8


TPL_S, TPL_E = None, None


def build_table(caption, header, rows, rel):
    tpl = x[slice(*table_after("Table 31: Final detection comparison"))] if TPL_S is None else None
    tblpr = re.search(r"<w:tblPr>.*?</w:tblPr>", tpl, re.S).group(0)
    tblpr = re.sub(r'<w:tblCaption w:val="[^"]*"/>', f'<w:tblCaption w:val="{escape(caption, {chr(34): "&quot;"})}"/>', tblpr)
    hdr_trpr = re.search(r"<w:trPr>.*?</w:trPr>", tpl, re.S).group(0)
    total = 8912
    ws = [round(total * r / sum(rel)) for r in rel]
    grid = "<w:tblGrid>" + "".join(f'<w:gridCol w:w="{w}"/>' for w in ws) + "</w:tblGrid>"

    def cell(t, head):
        shd = '<w:shd w:val="clear" w:color="auto" w:fill="FFE8E1"/>' if head else ""
        sg = [(a, True) for a, _ in segs(t)] if head else segs(t)
        return ('<w:tc><w:tcPr><w:tcW w:w="0" w:type="auto"/>' + shd + "</w:tcPr><w:p><w:pPr><w:pStyle w:val=\"Compact\"/>"
                '<w:spacing w:before="20" w:after="20"/></w:pPr>' + runs_xml(sg, "<w:sz w:val=\"20\"/>") + "</w:p></w:tc>")

    body = "<w:tr>" + hdr_trpr + "".join(cell(h, True) for h in header) + "</w:tr>"
    for r in rows:
        assert len(r) == len(header), r
        body += "<w:tr>" + "".join(cell(c, False) for c in r) + "</w:tr>"
    return "<w:tbl>" + tblpr + grid + body + "</w:tbl>"


def replace_table(caption, header, rows, rel):
    global x
    new = build_table(caption, header, rows, rel)
    s, e = table_after(caption)
    x = x[:s] + new + x[e:]
    LOG.append(("table", caption[:40]))


# ---------- images ----------
def png_size(b):
    return struct.unpack(">II", b[16:24])


def replace_figure(caption, png):
    global x
    s, _ = find(caption, style_not="TOC")
    ps = x.rfind("<w:p ", 0, s)
    fp = x[ps:s]
    assert "<w:drawing>" in fp, caption
    rid = re.search(r'r:embed="([^"]+)"', fp).group(1)
    rels = (U / "word/_rels/document.xml.rels").read_text(encoding="utf-8")
    target = re.search(rf'Id="{rid}"[^>]*Target="([^"]+)"', rels) or re.search(rf'Target="([^"]+)"[^>]*Id="{rid}"', rels)
    dst = U / "word" / target.group(1)
    assert dst.suffix.lower() == ".png", dst
    data = Path(png).read_bytes()
    dst.write_bytes(data)
    w, h = png_size(data)
    cx = int(re.search(r'<wp:extent cx="(\d+)"', fp).group(1))
    cy = round(cx * h / w)
    fp2 = re.sub(r'(<wp:extent cx="\d+" cy=")\d+', rf"\g<1>{cy}", fp)
    fp2 = re.sub(r'(<a:ext cx="\d+" cy=")\d+', rf"\g<1>{cy}", fp2)
    x = x[:ps] + fp2 + x[s:]
    LOG.append(("figure", caption[:30], dst.name))


# =====================================================================
# Chương I
sub("The most important outcomes are the following.",
    "YOLO26n counts trees with a mean absolute error of 2.039±0.086 trees per image over three seeds, against 2.638±1.345 for "
    "Faster R-CNN and 2.754±0.550 for DeepForest, while running about twice as fast on the same GPU and using four to five times "
    "less memory. Faster R-CNN, however, has the best detection quality (F1 0.863, mAP50 0.892), so no model is best on every metric.",
    "with all three detectors trained under the same pre-processing, the same 40-epoch budget and the same last-checkpoint rule, "
    "YOLO26n counts trees with a mean absolute error of 2.039 ± 0.086 trees per image over three seeds, against 1.971 ± 0.334 for "
    "DeepForest and 3.700 ± 0.251 for Faster R-CNN. YOLO26n and DeepForest are therefore equivalent in counting (the difference is "
    "smaller than the seed variation of DeepForest), while YOLO26n is about three times faster on the same GPU (2.06 versus 0.67 "
    "images/s on a Tesla T4), uses about four times less GPU memory, and on a laptop CPU after INT8 quantisation is 5–7 times faster "
    "than DeepForest and 7–13 times faster than Faster R-CNN. YOLO26n also has the highest F1 (0.850) and mAP50 (0.867); Faster "
    "R-CNN is best on near view but strongly under-counts far-view trees, so no model is best on every metric.")
sub("The main limitations, discussed with numbers",
    "very dense crown areas cannot be annotated tree by tree, so far-view error is an upper bound;",
    "the main baselines with YOLO-style pre-processing were chosen after their test results had been read (the reason for the "
    "choice is a same-condition comparison, not the test numbers);")
sub("The main limitations, discussed with numbers", "measured on one laptop and one video.",
    "measured on one laptop (six frames per source) and one video.")
rebuild("Supplementary baseline runs: 40 epochs without early stopping, and the same with the pre-processing of YOLO26n",
        "yoloprep: main baseline configuration (Faster R-CNN and DeepForest with the pre-processing of YOLO26n, 40 epochs, last "
        "checkpoint); e40: reference runs with 40 epochs and the original pre-processing of the baselines")
# Chương II
sub("AAA error reported as upper bound", "AAA error reported as upper bound",
    "every model-suggested AAA box reviewed by a person, so the AAA ground truth is treated as complete")
sub("Tables 38 to 40.", "Tables 38 to 40.", "Tables 38 to 40, 38b and 39b.")
sub("Dockerfile with health check; interface and inference run in one container",
    "run in one container (Section 3.5, Appendix A).",
    "run in one container; a self-contained demo image (Dockerfile.demo) with the INT8 models and demo videos (Section 3.5, Appendix A).")
# Chương IV
s_, e_ = find("The team could not fly its own UAV missions.")
p_ = x[s_:e_]
k_ = p_.rfind("<w:t>.</w:t>")
assert k_ > 0
x = x[:s_] + p_[:k_] + ('<w:t xml:space="preserve">. The three videos used only for the video demo and the tracking evaluation '
                        "(16341599, 19063469 and 4618279) were downloaded from Pexels (pexels.com); they are not part of the "
                        "training, validation or test sets of the detector.</w:t>") + p_[k_ + len("<w:t>.</w:t>"):] + x[e_:]
LOG.append(("append", "Pexels"))
rebuild("Consequences for reading the results:",
        "Consequences for reading the results: (i) all test numbers obtained before v6 (Review 2, v4, v5) were computed against "
        "incomplete ground truth and are not comparable with v6; (ii) in v6 the AAA labels were completed: 368 model-suggested boxes "
        "were added and each was reviewed by a person, with wrong suggestions deleted, so the AAA ground truth of v6 is treated as "
        "complete and false positives on AAA are model errors; (iii) random samples of AAA false positives contain banana plants, "
        "blurred crowns at the image border and extra boxes beside trees that were already counted, which are typical detector errors.")
cut_after("[state the core margin in pixels]", "The exact width of the border band",
          "There is no fixed pixel margin: each box is assigned to the tile whose centre is nearest to the box centre (nearest tile "
          "column and row) and is kept only if it was predicted by that tile, so the band discarded on each shared edge is half of "
          "the overlap (about 96 px for 640 px tiles with overlap 0.3); no additional edge margin is used (edge_margin = 0 in "
          "protocol_v6.yaml; function core_owner_mask in detection/inference/fusion.py). Untiled images are merged by NMS only.")
sub("Accuracy and responsible use.",
    "about 4.4 trees per image on dense far-view footage, where the error is an upper bound).",
    "about 4.4 trees per image for YOLO26n on dense far-view footage).")
# Chương V
sub("The number of OpenVINO inference threads was varied from 4 to 16",
    "2 to video decoding and 2 to OpenCV.",
    "2 to video decoding and 2 to OpenCV. Table 29 was measured with the early-stopping baselines and their original "
    "pre-processing. For the main baselines with YOLO-style pre-processing (Table 39b), eight threads were faster for Faster "
    "R-CNN (thai_lan 4.47 versus 6.77 s per frame), while four threads remained the fastest for DeepForest and YOLO26n; each "
    "model is therefore reported at its fastest setting.")
sub("Table 29: Seconds per frame (median of 6 validation", "versus OpenVINO threads",
    "versus OpenVINO threads (early-stopping baselines, original pre-processing)")
sub("Figure 19: Effect of the number of OpenVINO threads", "on per-frame latency",
    "on per-frame latency (early-stopping baselines, original pre-processing)")
insert_after("Container image and continuous integration.",
             new_para("Container image and continuous integration.",
                      "**Self-contained demo image.** Dockerfile.demo builds an image that already contains the INT8 detector, the "
                      "INT8 leaf classifier and the demo videos, so it can be copied to another machine with docker save / docker "
                      "load and started with a single docker run command, without mounting any folder (commands in README.md, "
                      "Appendix A)."))

# Chương VI – 1.1
sub("Table 30 recalls the training set-up of the three final models",
    "gives the final comparison over three seeds. The test set",
    "gives the final comparison over three seeds. All three detectors share the same pre-processing (that of YOLO26n), the same "
    "budget of 40 epochs without early stopping, the same last-checkpoint rule and the same post-processing (protocol_v6); they "
    "differ only in architecture and in each model’s own optimiser, learning rate and augmentation. The baselines trained with "
    "the original recipe of Fu et al. [1] (early stopping, 512 px tiles) are reported in Section 1.2 for comparison with the "
    "paper. The test set")
rebuild("YOLO26n counts best and most consistently.",
        "**YOLO26n and DeepForest count equally well.** Test MAE 2.039 ± 0.086 versus 1.971 ± 0.334: the difference (0.07) is "
        "smaller than the seed variation of DeepForest; on AAA 4.36 versus 4.28 and F1 0.850 versus 0.843. On validation YOLO26n "
        "is better (1.145 versus 1.241). The data do not show that either model counts better.")
replace_table("Table 30: Set-up of the final detection models",
              ["", "YOLO26n (A)", "Faster R-CNN R50-FPN", "DeepForest fine-tune"], [
                  ["**Schedule**", "1 stage, 40 fixed epochs, last.pt", "40 fixed epochs, no early stopping, last.ckpt",
                   "40 fixed epochs, no early stopping, last.ckpt"],
                  ["**Trained layers**", "First 11 layers frozen", "Last 3 backbone stages + heads", "Whole network"],
                  ["**Optimiser**", "AdamW, lr0 0.002, cosine", "SGD 0.005, warm-up 1,000 steps, ×0.1 at 67% and 89% of steps",
                   "SGD 0.001, reduced on plateau"],
                  ["**Input (identical)**", "CLAHE on the full image; thai 2048→1024 (0.4); YouTube tiles 640 (0.3; EEE 0.5); "
                   "Images_4 resized to 1024; YouTube ×2", "Same as YOLO26n", "Same as YOLO26n"],
                  ["**Deterministic**", "Yes (duplicate identical)", "No (#38 vs #46)", "Not checked (no duplicate run)"],
                  ["**Seeds (runs)**", "42, 43, 44 (#21, #23, #26)", "42, 43, 44 (#46, #41, #42)", "42, 43, 44 (#37, #43, #45)"],
                  ["**Training GPU**", "Kaggle T4", "AWS A10G (s42), L40S (s43, s44)", "Kaggle T4 (s42), AWS L40S (s43), A10G (s44)"],
              ], [17, 28, 27, 28])
replace_table("Table 31: Final detection comparison",
              ["Metric", "YOLO26n (A)", "Faster R-CNN (YOLO-style pre-proc.)", "DeepForest (YOLO-style pre-proc.)"], [
                  ["**MAE (trees/image) ↓**", "2.039 ± 0.086", "3.700 ± 0.251", "**1.971 ± 0.334**"],
                  ["**RMSE ↓**", "3.32 ± 0.31", "7.19 ± 0.42", "**3.02 ± 0.43**"],
                  ["**Bias (+ = over-count)**", "−1.08 ± 0.50", "−3.09 ± 0.26", "**+0.63 ± 0.97**"],
                  ["**Precision / Recall**", "0.870 / 0.831", "**0.909** / 0.794", "0.833 / **0.854**"],
                  ["**F1**", "**0.850 ± 0.002**", "0.847 ± 0.003", "0.843 ± 0.004"],
                  ["**mAP50 / mAP50:95**", "**0.867** / 0.394", "0.809 / **0.396**", "0.860 / 0.369"],
                  ["**thai_lan: MAE / F1**", "1.157 ± 0.150 / **0.894**", "**0.987 ± 0.146 / 0.894**", "1.093 ± 0.067 / 0.870"],
                  ["**AAA: MAE / F1**", "4.36 ± 0.61 / **0.835**", "10.84 ± 0.66 / 0.830", "**4.28 ± 1.05** / 0.834"],
                  ["**Validation: MAE / F1**", "**1.145** ± 0.038 / **0.915**", "1.239 ± 0.070 / 0.909", "1.241 ± 0.033 / 0.910"],
                  ["**Test MAE per seed (42 / 43 / 44)**", "1.99 / 2.14 / 1.99", "3.81 / 3.88 / 3.41", "2.35 / 1.86 / 1.71"],
                  ["**Throughput (images/s, T4) / peak GPU memory**", "**2.06 / 133 MB**",
                   "Not measured on T4 (trained on AWS: L40S 3.7–4.2, A10G 2.4 images/s)", "0.67 (seed 42) / 503 MB"],
                  ["**CPU i7-1260P INT8, seed 42 (s/frame, thai | AAA)**", "**0.59 | 0.40** (4 threads)", "4.47 | 5.28 (8 threads)",
                   "3.03 | 2.93 (4 threads)"],
                  ["**Confidence threshold on val (thai | YouTube)**", "0.59–0.60 | 0.33–0.47", "0.10–0.57 | 0.01–0.02",
                   "0.58–0.60 | 0.34–0.55"],
              ], [31, 21, 24, 24])
replace_table("Table 32: Final detection results per seed",
              ["Model", "Seed", "Run", "MAE", "Bias", "F1", "mAP50", "thai MAE", "AAA MAE"], [
                  ["YOLO26n (A)", "42", "#21", "1.986", "−1.232", "0.852", "0.868", "1.070", "4.395"],
                  ["", "43", "#23", "2.138", "−1.486", "0.848", "0.866", "1.070", "4.947"],
                  ["", "44", "#26", "1.993", "−0.529", "0.849", "0.866", "1.330", "3.737"],
                  ["Faster R-CNN (YOLO-style)", "42", "#46", "3.812", "−3.116", "0.846", "0.807", "0.940", "11.368"],
                  ["", "43", "#41", "3.877", "−3.341", "0.845", "0.806", "1.150", "11.053"],
                  ["", "44", "#42", "3.413", "−2.819", "0.851", "0.815", "0.870", "10.105"],
                  ["DeepForest (YOLO-style)", "42", "#37", "2.348", "+1.754", "0.841", "0.862", "1.170", "5.447"],
                  ["", "43", "#43", "1.855", "+0.101", "0.841", "0.858", "1.050", "3.974"],
                  ["", "44", "#45", "1.710", "+0.043", "0.847", "0.860", "1.060", "3.421"],
              ], [24, 7, 7, 9, 10, 9, 10, 12, 12])
replace_figure("Figure 20: Final detection results on split v6", FIG / "fig20_final_detection.png")
replace_figure("Figure 21: Left: test MAE of each seed", FIG / "fig21_seed_domain.png")
rebuild("Figure 21: Left: test MAE of each seed",
        "Figure 21: Left: test MAE of each seed (line = mean). Right: MAE per domain (thai_lan near view vs. AAA far view)")
replace_figure("Figure 22: Throughput and peak GPU memory", FIG / "fig22_t4_throughput_memory.png")
rebuild("Figure 22: Throughput and peak GPU memory",
        "Figure 22: Throughput and peak GPU memory of the full pipelines on Tesla T4 (Faster R-CNN with YOLO-style "
        "pre-processing was trained on AWS and not measured on T4)")
delete("baselines on the same GPU and uses 4–5 times less memory.")
old_frcnn = ptext(x[slice(*find("Faster R-CNN detects best but counts less reliably."))])
old_df = ptext(x[slice(*find("DeepForest is best on near view but worst on far view."))])
rebuild("Faster R-CNN detects best but counts less reliably.",
        "**YOLO26n is the cheapest and most stable.** It has about three times the T4 throughput of DeepForest (2.06 versus 0.67 "
        "images/s) with about four times less GPU memory (133 versus 503 MB); on the laptop CPU with INT8 it is 5–7 times faster "
        "than DeepForest and 7–13 times faster than Faster R-CNN (Table 39b). Its MAE varies less between seeds (± 0.09 versus "
        "± 0.33 for DeepForest).")
rebuild("DeepForest is best on near view but worst on far view.",
        "**YOLO26n has the best detection quality:** the highest F1 (0.850) and mAP50 (0.867). Faster R-CNN has the highest "
        "precision (0.909); mAP50:95 is equal for the two (0.396 versus 0.394).")
rebuild("No model is best on every metric. YOLO26n is selected because the main goal",
        "**Faster R-CNN is best on near view but under-counts far view.** Its thai_lan MAE is the lowest (0.987), but it misses "
        "many AAA trees in all three seeds (MAE 10.84 ± 0.66, bias −10.5, recall 0.794). Its YouTube threshold selected on "
        "validation is already at the bottom of the grid (0.01–0.02), so the missing trees cannot be recovered by the threshold; "
        "Section 1.2 traces them to the RoI classification head.")
rebuild("Far view remains the hard case. AAA errors (4.4–7.6",
        "**No model is best on every metric.** YOLO26n is selected because it reaches the counting accuracy of the best baseline "
        "at a much lower cost, not because it wins every metric.")
insert_after("No model is best on every metric. YOLO26n is selected because it reaches",
             new_para("No model is best on every metric. YOLO26n is selected because it reaches",
                      "**Far view remains the hard case.** AAA errors are about four times the near-view errors for YOLO26n and "
                      "DeepForest (4.36 versus 1.16; 4.28 versus 1.09) and eleven times for Faster R-CNN (10.84 versus 0.99). The "
                      "AAA labels were completed and every model-suggested box was reviewed by a person, so false positives on AAA "
                      "are model errors (banana plants, blurred crowns at the border, extra boxes beside counted trees)."))
insert_after("Validation does not predict AAA well.",
             new_para("Validation does not predict AAA well.",
                      "**Limitation of the choice.** The YOLO-style baseline runs were trained and their test results were read "
                      "(08–09/12) before the team chose them as the main baselines (11/12). The reason for the choice is a "
                      "same-condition comparison (same pre-processing, budget and checkpoint rule for all three models), not the "
                      "test numbers; this order is reported here as a deviation."))
sub("Duplicate runs of the same seed (caused by the Kaggle CLI)", "the first finished run is used.",
    "the first finished run is used. For the YOLO-style Faster R-CNN, the interrupted Kaggle run #38 and the AWS run #46 of the "
    "same seed differ by 0.008 in validation mAP50 per epoch on average (at most 0.029).")
# 1.2
rebuild("1.2 Supplementary baseline runs: same training budget",
        "1.2 Reference baselines: original recipe (early stopping) and 40-epoch runs")
rebuild("After the final table had been read, two follow-up experiments",
        "The baselines were first trained with the recipe of Fu et al. [1] (early stopping, best checkpoint, 512 px tiles with "
        "overlap 0.25, no CLAHE; runs #24–#30) and scored with protocol_v6; these runs reproduce the paper and were the final "
        "table until 11/12 (test MAE 2.638 ± 1.345 for Faster R-CNN and 2.754 ± 0.550 for DeepForest). Two follow-up experiments "
        "(08–09/12, runs #35–#47) then tested whether the baselines were disadvantaged by their training budget or by the "
        "pre-processing taken from the paper: 40 epochs (e40) and 40 epochs with YOLO-style pre-processing (yoloprep). On 11/12 "
        "the team chose the yoloprep runs as the main baselines (Table 31), so that all three models are compared under the same "
        "conditions; this choice was made after their test results had been read (Section 1.1). Before any result was available, "
        "three validation criteria were written down: compared with the 40-epoch run of the same seed, YOLO-style pre-processing "
        "counts as helpful if (a) the validation mAP50 does not drop after its peak, (b) the maximum recall on validation is higher "
        "and (c) the validation AP50 is higher. Only validation is used for conclusions; the far-view test video AAA is reported only.")
rebuild("Table 33: Supplementary baseline runs compared",
        "Table 33: Baseline variants compared with YOLO26n (split v6, protocol_v6, mean ± std over 3 seeds)")
t0, t1 = table_after("Table 33: Baseline variants compared")
tb = x[t0:t1]
for a, b in [("YOLO26n A (final)", "YOLO26n A (proposed)"),
             ("Faster R-CNN v6 (early stopping, final)", "Faster R-CNN v6 (early stopping, original recipe)"),
             ("DeepForest v6 (early stopping, final)", "DeepForest v6 (early stopping, original recipe)"),
             (">Faster R-CNN yoloprep<", ">Faster R-CNN yoloprep (main baseline)<"),
             (">DeepForest yoloprep<", ">DeepForest yoloprep (main baseline)<")]:
    assert tb.count(a) == 1, a
    tb = tb.replace(a, b)
x = x[:t0] + tb + x[t1:]
LOG.append(("table33", "labels"))
s_, e_ = find("Faster R-CNN does not benefit from a longer budget.")
blt = ppr(x[s_:e_])
moved = ""
for old, lead in [(old_frcnn, "Faster R-CNN detects best but counts less reliably."),
                  (old_df, "DeepForest is best on near view but worst on far view.")]:
    rest = old[len(lead):]
    moved += "<w:p>" + blt + runs_xml([("With the original recipe (early stopping), " + lead, True),
                                         (rest, False)]) + "</w:p>"
x = x[:s_] + moved + x[s_:]
LOG.append(("moved", "2 bullets to 1.2"))
sub("DeepForest benefits from YOLO-style pre-processing on far view.",
    "Selection on validation would therefore still choose YOLO26n.",
    "On validation YOLO26n remains better (1.145 versus 1.24).")
# 1.5 INT8 / speed
sub("Table 38: FP32 → INT8 quality (seed 42, protocol_v6)", "(seed 42, protocol_v6)",
    "(seed 42, protocol_v6; early-stopping baselines)")
p38 = new_para("INT8 quantisation hardly changes detection quality",
               "Table 38 refers to the early-stopping baselines. For the main baselines with YOLO-style pre-processing, Table 38b "
               "gives the same comparison. INT8 changes F1 and mAP50 by at most 0.007. The MAE changes (Faster R-CNN 3.81 → 4.18, "
               "DeepForest 2.35 → 2.06) come mainly from the thresholds re-selected on validation; the lower MAE of the INT8 "
               "DeepForest does not mean that INT8 is better. The near-view threshold of the INT8 DeepForest (0.60) is at the edge "
               "of the grid.")
c38 = '<w:p><w:pPr><w:pStyle w:val="TableCaption"/></w:pPr>' + runs_xml([("Table 38b: FP32 → INT8 quality of the main baselines (seed 42, protocol_v6)", False)]) + "</w:p>"
t38 = build_table("Table 38b: FP32 → INT8 quality of the main baselines (seed 42, protocol_v6)",
                  ["Model", "Val MAE", "Test MAE", "Test F1", "Test mAP50", "thai test MAE", "AAA test MAE", "Threshold (thai | YT)"], [
                      ["Faster R-CNN (YOLO-style)", "1.18 → 1.22", "3.81 → 4.18", "0.846 → 0.839", "0.807 → 0.807", "0.94 → 1.01",
                       "11.37 → 12.53", "0.10 | 0.02 → 0.03 | 0.04"],
                      ["DeepForest (YOLO-style)", "1.28 → 1.23", "2.35 → 2.06", "0.841 → 0.843", "0.862 → 0.865", "1.17 → 1.18",
                       "5.45 → 4.37", "0.58 | 0.34 → 0.60 | 0.43"]], [17, 10, 10, 11, 11, 10, 11, 14])
insert_after("INT8 quantisation hardly changes detection quality", p38 + c38 + t38)
replace_figure("Figure 25: Test MAE and F1 before (FP32, GPU)", FIG / "fig25_int8_seed42.png")
sub("Table 39: Time per detected frame by component", "(ms; INT8, i7-1260P, 4K video)",
    "(ms; INT8, i7-1260P, 4K video; early-stopping baselines, original pre-processing)")
sub("Figure 26: Per-frame latency by pipeline component", "on CPU (log scale)",
    "on CPU (log scale; early-stopping baselines, original pre-processing)")
p39 = new_para("Table 39 and Figure 26 split the per-frame time",
               "**Speed of the final models.** Table 39 was measured with the early-stopping baselines inside the video pipeline. "
               "Table 39b gives the time per frame of the full detection pipeline (CLAHE, tiling, inference and core_nms) for the "
               "three final models on six validation/test frames per source, after warm-up, with each model at its fastest number "
               "of threads. YOLO26n is 5–7 times faster than DeepForest and 7–13 times faster than Faster R-CNN. A first run, made "
               "while another container was running on the laptop, was about twice as slow for YOLO26n and was discarded.")
c39 = '<w:p><w:pPr><w:pStyle w:val="TableCaption"/></w:pPr>' + runs_xml([("Table 39b: Seconds per frame of the final models (median of 6 frames per source; INT8, i7-1260P, batch 1)", False)]) + "</w:p>"
t39 = build_table("Table 39b: Seconds per frame of the final models (median of 6 frames per source; INT8, i7-1260P, batch 1)",
                  ["Source (tiles/frame)", "YOLO26n (4 threads)", "Faster R-CNN, YOLO-style (8 threads)", "DeepForest, YOLO-style (4 threads)"], [
                      ["thai_lan (6)", "0.59", "4.47", "3.03"], ["Images_4 (untiled)", "0.12", "0.84", "0.58"],
                      ["EEE (15)", "0.70", "8.97", "5.10"], ["AAA (8)", "0.40", "5.28", "2.93"]], [28, 24, 24, 24])
insert_after("A first measurement had used a NumPy colour conversion", p39 + c39 + t39)
# Discussion / Conclusion
cut_after("MRQ. Under the leakage-controlled split v6", " Under the leakage-controlled split v6",
          " Under the leakage-controlled split v6 and the frozen protocol_v6, with all detectors trained under the same "
          "pre-processing, budget and checkpoint rule, YOLO26n counts coconut trees as accurately as the best baseline (test MAE "
          "2.039 ± 0.086 versus 1.971 ± 0.334 for DeepForest and 3.700 ± 0.251 for Faster R-CNN; validation MAE 1.145 versus 1.241 "
          "and 1.239) and has the highest F1 and mAP50, while being about three times faster than DeepForest on a T4 GPU and 5–13 "
          "times faster than the baselines on a laptop CPU with INT8 (0.12–0.70 s per frame, Table 39b). Hypothesis H1 is therefore "
          "supported for speed and stability; in counting accuracy YOLO26n is equivalent to, not better than, DeepForest. With the "
          "original recipe of the paper (Section 1.2) the baselines counted less accurately on far view, which shows that part of "
          "their far-view gap came from the pre-processing taken from the paper rather than from the architecture. For leaf "
          "classification, YOLO26n-cls is not competitive in accuracy: ConvNeXt-Tiny is clearly better (macro-F1 +0.111, 95% CI "
          "0.039–0.192), and YOLO26n-cls is indistinguishable from EfficientNetV2-S. YOLO26n-cls is retained only for fast deployment.")
sub("Label quality. Every AAA box suggested by the model",
    "was reviewed by a person, so the remaining risk is coverage only (trees that the model did not suggest may still be missing) "
    "and the densest areas could not be labelled; far-view error is an upper bound and precision a lower bound.",
    "was reviewed by a person and wrong suggestions were deleted, so the v6 ground truth of AAA is treated as complete and false "
    "positives on AAA are model errors.")
rebuild("YOLO26n has the lowest mean MAE and is the most stable counter",
        "**YOLO26n counts as accurately as the best baseline at a much lower cost.** On split v6 under a frozen protocol and with "
        "the same pre-processing and training budget for all models, YOLO26n reached a test MAE of 2.039 ± 0.086 trees per image "
        "(DeepForest 1.971 ± 0.334, Faster R-CNN 3.700 ± 0.251), with the highest F1 (0.850) and mAP50 (0.867), about 2.06 "
        "images/s on a Tesla T4 (DeepForest 0.67) and 133 MB of GPU memory. Faster R-CNN is best on near view but under-counts the "
        "far-view video in every seed. With the original recipe of the paper the baselines reached 2.638 ± 1.345 (Faster R-CNN) "
        "and 2.754 ± 0.550 (DeepForest) (Chapter VI, Section 1.2).")
rebuild("Far view is the open problem. Errors on the far-view test video",
        "**Far view is the open problem.** Errors on the far-view test video (4.3–10.8 trees per frame) are about four times "
        "(YOLO26n, DeepForest) to eleven times (Faster R-CNN) those on near view (1.0–1.2).")
rebuild("CPU deployment is feasible. INT8 quantisation changed",
        "**CPU deployment is feasible.** INT8 quantisation changed F1 and mAP50 by at most 0.007; on an Intel i7-1260P YOLO26n "
        "processes a 4K detection keyframe of the video demo in 0.37–0.46 s and a frame of the test sources in 0.12–0.70 s, 5–7 "
        "times faster than DeepForest and 7–13 times faster than Faster R-CNN with the same pre-processing; the INT8 classifier "
        "needs 44 ms per 1024 px image.")
sub("The objectives O1–O6 were achieved.", "(YOLO26n is at least as accurate in counting and much cheaper)",
    "(YOLO26n counts as accurately as the best baseline and is much cheaper)")
sub("Limitations. (i) The far-view test set is a single video",
    "(ii) Dense areas could not be labelled tree by tree and every model-suggested AAA box was reviewed by a person, but trees "
    "the model did not suggest may still be missing; far-view errors are upper bounds.",
    "(ii) The main baselines with YOLO-style pre-processing were chosen after their test results had been read; the choice rests "
    "on equal training conditions, not on the test numbers.")

sub("SRQ3 (quantisation).", "by at most 0.005 (H4 supported)",
    "by at most 0.007 for the final models (at most 0.005 for the early-stopping baselines; H4 supported)")
assert "upper bound" not in "".join(ptext(m.group(0)) for m in PARA.finditer(x)), "còn 'upper bound'"
DOC.write_text(x, encoding="utf-8")
for r in LOG:
    print(*r)
print(len(LOG), "thao tác")
