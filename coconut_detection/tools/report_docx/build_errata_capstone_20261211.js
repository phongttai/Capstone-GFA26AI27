// Danh sách sửa cho docs/FA26AI41_Capstone_Final_Report.pdf (bản 11/12, 120 trang) theo các quyết định ngày 11/12.
// Run from D:/KLTN_Code:  NODE_PATH=<dir with node_modules/docx> node coconut_detection/tools/report_docx/build_errata_capstone_20261211.js
// Nguồn số liệu: outputs/final_protocol_v6/comparison_yoloprep/comparison.csv, frcnn_yp_3seeds/, df_yp_3seeds/,
// outputs/cpu_int8_v6_yoloprep/ (score_frcnn, score_df, bench_idle_20261211.csv).
const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, ShadingType,
  HeadingLevel, AlignmentType, LevelFormat, BorderStyle, Header, Footer, PageNumber,
} = require("docx");

const OUT = "docs/danh_sach_sua_Capstone_Report_20261211.docx";
const FONT = "Arial";
const W = 9638; // A4 with 1 in margins (DXA)
const border = { style: BorderStyle.SINGLE, size: 4, color: "999999" };
const borders = { top: border, bottom: border, left: border, right: border };

const runs = (t, o = {}) => {
  // **bold** segments
  const parts = String(t).split(/(\*\*[^*]+\*\*)/);
  return parts.filter((p) => p).map((p) =>
    p.startsWith("**") ? new TextRun({ ...o, text: p.slice(2, -2), bold: true }) : new TextRun({ text: p, ...o }));
};
const P = (t, o = {}) => new Paragraph({ children: runs(t, o.run || {}), spacing: { after: 100 }, ...o.para });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const LI = (t) => new Paragraph({ numbering: { reference: "b", level: 0 }, children: runs(t), spacing: { after: 60 } });

function cell(t, w, o = {}) {
  const paras = (Array.isArray(t) ? t : [t]).map((x) =>
    x instanceof Paragraph ? x : new Paragraph({ children: runs(x, { size: o.size || 19, bold: o.bold }) }));
  return new TableCell({
    borders, width: { size: w, type: WidthType.DXA },
    shading: o.fill ? { fill: o.fill, type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 }, children: paras,
  });
}
function T(headers, rows, rel, size = 18) {
  const tot = rel.reduce((a, b) => a + b, 0);
  const ws = rel.map((r) => Math.floor((W * r) / tot));
  ws[ws.length - 1] = W - ws.slice(0, -1).reduce((a, b) => a + b, 0);
  const tr = [];
  if (headers) tr.push(new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, ws[i], { bold: true, fill: "D9E2F3", size })) }));
  rows.forEach((r) => tr.push(new TableRow({ children: r.map((c, i) => cell(c, ws[i], { size })) })));
  return [new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: ws, rows: tr }), new Paragraph({ spacing: { after: 120 }, children: [] })];
}
// one edit: page, place, old, new, note
let N = 0;
const EDITS = [];
function E(page, place, oldT, newT, note) {
  N += 1;
  EDITS.push([String(N), page, place]);
  const rows = [["Trang " + page, place]];
  if (oldT) rows.push(["Câu cũ", oldT]);
  rows.push([oldT ? "Câu mới" : "Thêm", newT]);
  if (note) rows.push(["Ghi chú", note]);
  return [H2(`S${N}. Trang ${page} – ${place}`), ...T(null, rows, [14, 86], 19)];
}

// ---------------- new tables (English, ready to paste) ----------------
const t30 = T(["", "YOLO26n (A)", "Faster R-CNN R50-FPN", "DeepForest fine-tune"], [
  ["Schedule", "1 stage, 40 fixed epochs, last.pt", "40 fixed epochs, no early stopping, last.ckpt", "40 fixed epochs, no early stopping, last.ckpt"],
  ["Trained layers", "First 11 layers frozen", "Last 3 backbone stages + heads", "Whole network"],
  ["Optimiser", "AdamW, lr0 0.002, cosine", "SGD 0.005, warm-up 1,000 steps, ×0.1 at 67% and 89% of steps", "SGD 0.001, reduced on plateau"],
  ["Input (identical for all three)", "CLAHE on the full image; thai_lan 2048 px windows → 1024 (overlap 0.4); YouTube 640 px tiles (0.3; EEE 0.5); Images_4 resized to 1024; YouTube frames ×2", "Same as YOLO26n", "Same as YOLO26n"],
  ["Deterministic", "Yes (duplicate identical)", "No (#38 vs #46)", "Not checked (no duplicate run)"],
  ["Seeds (runs)", "42, 43, 44 (#21, #23, #26)", "42, 43, 44 (#46, #41, #42)", "42, 43, 44 (#37, #43, #45)"],
  ["Training GPU", "Kaggle T4", "AWS A10G (s42), L40S (s43, s44)", "Kaggle T4 (s42), AWS L40S (s43), A10G (s44)"],
], [18, 27, 27, 28]);

const t31 = T(["Metric", "YOLO26n (A)", "Faster R-CNN (YOLO-style pre-proc.)", "DeepForest (YOLO-style pre-proc.)"], [
  ["MAE (trees/image) ↓", "2.039 ± 0.086", "3.700 ± 0.251", "**1.971 ± 0.334**"],
  ["RMSE ↓", "3.32 ± 0.31", "7.19 ± 0.42", "**3.02 ± 0.43**"],
  ["Bias (+ = over-count)", "−1.08 ± 0.50", "−3.09 ± 0.26", "**+0.63 ± 0.97**"],
  ["Precision / Recall", "0.870 / 0.831", "**0.909** / 0.794", "0.833 / **0.854**"],
  ["F1", "**0.850 ± 0.002**", "0.847 ± 0.003", "0.843 ± 0.004"],
  ["mAP50 / mAP50:95", "**0.867** / 0.394", "0.809 / **0.396**", "0.860 / 0.369"],
  ["thai_lan: MAE / F1", "1.157 ± 0.150 / **0.894**", "**0.987 ± 0.146** / **0.894**", "1.093 ± 0.067 / 0.870"],
  ["AAA: MAE / F1", "4.36 ± 0.61 / **0.835**", "10.84 ± 0.66 / 0.830", "**4.28 ± 1.05** / 0.834"],
  ["Validation: MAE / F1", "**1.145** ± 0.038 / **0.915**", "1.239 ± 0.070 / 0.909", "1.241 ± 0.033 / 0.910"],
  ["Test MAE per seed (42 / 43 / 44)", "1.99 / 2.14 / 1.99", "3.81 / 3.88 / 3.41", "2.35 / 1.86 / 1.71"],
  ["Throughput (images/s, T4) / peak GPU memory", "**2.06 / 133 MB**", "Not measured on T4 (trained on AWS: L40S 3.7–4.2, A10G 2.4 images/s)", "0.67 (seed 42) / 503 MB"],
  ["CPU i7-1260P INT8, seed 42 (s/frame, thai | AAA)", "**0.59 | 0.40** (4 threads)", "4.47 | 5.28 (8 threads)", "3.03 | 2.93 (4 threads)"],
  ["Confidence threshold on val (thai | YouTube)", "0.59–0.60 | 0.33–0.47", "0.10–0.57 | 0.01–0.02", "0.58–0.60 | 0.34–0.55"],
], [28, 22, 25, 25]);

const t32 = T(["Model", "Seed", "Run", "MAE", "Bias", "F1", "mAP50", "thai MAE", "AAA MAE"], [
  ["YOLO26n (A)", "42", "#21", "1.986", "−1.232", "0.852", "0.868", "1.070", "4.395"],
  ["", "43", "#23", "2.138", "−1.486", "0.848", "0.866", "1.070", "4.947"],
  ["", "44", "#26", "1.993", "−0.529", "0.849", "0.866", "1.330", "3.737"],
  ["Faster R-CNN (YOLO-style)", "42", "#46", "3.812", "−3.116", "0.846", "0.807", "0.940", "11.368"],
  ["", "43", "#41", "3.877", "−3.341", "0.845", "0.806", "1.150", "11.053"],
  ["", "44", "#42", "3.413", "−2.819", "0.851", "0.815", "0.870", "10.105"],
  ["DeepForest (YOLO-style)", "42", "#37", "2.348", "+1.754", "0.841", "0.862", "1.170", "5.447"],
  ["", "43", "#43", "1.855", "+0.101", "0.841", "0.858", "1.050", "3.974"],
  ["", "44", "#45", "1.710", "+0.043", "0.847", "0.860", "1.060", "3.421"],
], [22, 7, 7, 9, 10, 9, 10, 12, 12]);

const t38b = T(["Model (seed 42)", "Val MAE", "Test MAE", "Test F1", "Test mAP50", "thai test MAE", "AAA test MAE", "Threshold (thai | YT)"], [
  ["Faster R-CNN (YOLO-style)", "1.18 → 1.22", "3.81 → 4.18", "0.846 → 0.839", "0.807 → 0.807", "0.94 → 1.01", "11.37 → 12.53", "0.10 | 0.02 → 0.03 | 0.04"],
  ["DeepForest (YOLO-style)", "1.28 → 1.23", "2.35 → 2.06", "0.841 → 0.843", "0.862 → 0.865", "1.17 → 1.18", "5.45 → 4.37", "0.58 | 0.34 → 0.60 | 0.43"],
], [19, 11, 11, 12, 12, 11, 12, 12]);

const t39b = T(["Source (tiles/frame)", "YOLO26n (4 threads)", "Faster R-CNN (8 threads)", "DeepForest (4 threads)"], [
  ["thai_lan (6)", "0.59", "4.47", "3.03"],
  ["Images_4 (untiled)", "0.12", "0.84", "0.58"],
  ["EEE (15)", "0.70", "8.97", "5.10"],
  ["AAA (8)", "0.40", "5.28", "2.93"],
], [28, 24, 24, 24]);

// ---------------- document body ----------------
const body = [];
body.push(new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("Danh sách sửa Capstone Final Report (bản 11/12)")] }));
body.push(P("File cần sửa: docs/FA26AI41_Capstone_Final_Report.pdf (120 trang). Trên máy không có file nguồn (.docx), và bản Word chuyển từ PDF bị mất hình, lệch bảng. Vì vậy tài liệu này liệt kê từng chỗ cần sửa: trang, vị trí, câu cũ và câu mới. Câu mới viết sẵn bằng tiếng Anh, chỉ cần dán vào bản nguồn của nhóm."));
body.push(P("**Căn cứ:** các quyết định ngày 11/12/2026. (1) Baseline detection chính là bản dùng tiền xử lý của YOLO (CLAHE, tile như YOLO, 40 epoch, checkpoint cuối); bản công thức gốc (dừng sớm) chỉ để đối chiếu với Fu et al. (2) Nhãn AAA đã được gán đầy đủ và duyệt tay, nên bỏ mọi câu “upper bound / lower bound” và câu về chấm mù FP. (3) Đã đo CPU INT8 cho baseline chính. (4) Đã có image Docker tự chứa cho demo."));
body.push(P("**Thứ tự nên làm:** sửa Chương VI mục 1.1–1.2 trước (S12–S19), vì các chỗ khác trích số từ đó. Sau đó sửa các câu rời, rồi cập nhật mục lục bảng và hình (S28). Số trang ghi theo PDF hiện tại."));

body.push(H1("1. Tổng quan các chỗ sửa"));
// placeholder table filled after edits are built
const overviewIdx = body.length;

body.push(H1("2. Sửa nội dung (có câu mới viết sẵn)"));
body.push(...E("13", "Chương I, đoạn “The most important outcomes…”",
  "…YOLO26n counts trees with a mean absolute error of 2.039±0.086 trees per image over three seeds, against 2.638±1.345 for Faster R-CNN and 2.754±0.550 for DeepForest, while running about twice as fast on the same GPU and using four to five times less memory. Faster R-CNN, however, has the best detection quality (F1 0.863, mAP50 0.892), so no model is best on every metric.",
  "…with all three detectors trained under the same pre-processing, the same 40-epoch budget and the same last-checkpoint rule, YOLO26n counts trees with a mean absolute error of 2.039 ± 0.086 trees per image over three seeds, against 1.971 ± 0.334 for DeepForest and 3.700 ± 0.251 for Faster R-CNN. YOLO26n and DeepForest are therefore equivalent in counting (the difference is smaller than the seed variation of DeepForest), while YOLO26n is about three times faster on the same GPU (2.06 versus 0.67 images/s on a Tesla T4), uses about four times less GPU memory, and on a laptop CPU after INT8 quantisation is 5–7 times faster than DeepForest and 7–13 times faster than Faster R-CNN. YOLO26n also has the highest F1 (0.850) and mAP50 (0.867); Faster R-CNN is best on near view but strongly under-counts far-view trees, so no model is best on every metric.",
  "Giữ nguyên phần đầu câu (split v6, 138 ảnh, 3.379 cây) và câu về classification phía sau."));
body.push(...E("17", "Chương I, đoạn giới hạn “The main limitations…”",
  "very dense crown areas cannot be annotated tree by tree, so far-view error is an upper bound;",
  "the main baselines with YOLO-style pre-processing were chosen after their test results had been read (the reason for the choice is a same-condition comparison, not the test numbers);",
  "Cuối đoạn: đổi “measured on one laptop and one video” thành “measured on one laptop (six frames per source) and one video”."));
body.push(...E("7", "Bảng thuật ngữ, dòng “e40, yoloprep”",
  "e40, yoloprep – Supplementary baseline runs: 40 epochs without early stopping, and the same with the pre-processing of YOLO26n",
  "yoloprep – Main baseline configuration: Faster R-CNN and DeepForest with the pre-processing of YOLO26n, 40 epochs, last checkpoint. e40 – Reference runs: 40 epochs without early stopping with the original pre-processing of the baselines"));
body.push(...E("23", "Bảng 7 (Risk register), ô cuối hàng nhãn",
  "Labels completed on 03/11, 26/11, 27/11; Images_1/5/7 removed; AAA error reported as upper bound",
  "Labels completed on 03/11, 26/11, 27/11; Images_1/5/7 removed; every model-suggested AAA box reviewed by a person, so the AAA ground truth is treated as complete"));
body.push(...E("28", "Bảng 10 (Task 3 self-assessment)",
  "Hàng 4: “Tables 38 to 40.” — Hàng 7: “Dockerfile with health check; interface and inference run in one container…”",
  "Hàng 4: “Tables 38 to 40, 38b and 39b.” — Hàng 7: “Dockerfile with health check; interface and inference run in one container; a self-contained demo image (Dockerfile.demo) with the INT8 models and demo videos (Section 3.5, Appendix A).”",
  "Hàng 11 (“plagiarism check pending”): nhóm cập nhật trạng thái thật (xem mục 3)."));
body.push(...E("36", "Chương IV mục dữ liệu UAV, sau câu về nguồn video YouTube",
  null,
  "The three videos used only for the video demo and the tracking evaluation (16341599, 19063469 and 4618279) were downloaded from Pexels (pexels.com); they are not part of the training, validation or test sets of the detector.",
  "Chỗ trống “[source URLs to be added in Appendix A]” vẫn cần nhóm điền (mục 3). Nhóm kiểm lại link Pexels và giấy phép trước khi ghi vào Phụ lục A."));
body.push(...E("42", "Chương IV, đoạn “Consequences for reading the results”, ý (ii) và (iii)",
  "(ii) even in v6, the most overlapping crown areas of AAA could not be boxed tree by tree, so the AAA counting error is an upper bound and its precision/F1 a lower bound; (iii) not every false positive is an unlabelled tree—random samples of AAA false positives also contain banana plants and blurred boxes at the image border. A blind rating of 120 false positives (40 per model) was prepared to quantify this but had not been completed. A proposed but not implemented remedy is to mark “ignore regions” in the densest areas (as COCO’s iscrowd) and exclude both predictions and ground truth inside them.",
  "(ii) in v6 the AAA labels were completed: 368 model-suggested boxes were added and each was reviewed by a person, with wrong suggestions deleted, so the AAA ground truth of v6 is treated as complete and false positives on AAA are model errors; (iii) random samples of AAA false positives contain banana plants, blurred crowns at the image border and extra boxes beside trees that were already counted, which are typical detector errors."));
body.push(...E("48", "Chương IV mục 3.6, ý core_nms (chỗ trống)",
  "The exact width of the border band is fixed in protocol_v6.yaml [state the core margin in pixels].",
  "There is no fixed pixel margin: each box is assigned to the tile whose centre is nearest to the box centre (nearest tile column and row) and is kept only if it was predicted by that tile, so the band discarded on each shared edge is half of the overlap (about 96 px for 640 px tiles with overlap 0.3); no additional edge margin is used (edge_margin = 0 in protocol_v6.yaml; code: detection/inference/fusion.py, core_owner_mask). Untiled images are merged by NMS only.",
  "Đã kiểm trong code: core_owner_mask chọn tile có tâm gần nhất theo cột/hàng; protocol_v6.yaml có edge_margin_grid: [0.0]."));
body.push(...E("57–58", "Chương IV mục đạo đức, ý “Accuracy and responsible use”",
  "(MAE about 2 trees per image overall, but about 4.4 trees per image on dense far-view footage, where the error is an upper bound).",
  "(MAE about 2 trees per image overall, but about 4.4 trees per image for YOLO26n on dense far-view footage)."));
body.push(...E("61–62", "Chương V mục 3.3 Thread allocation, sau Bảng 29",
  null,
  "Table 29 was measured with the early-stopping baselines and their original pre-processing. For the main baselines with YOLO-style pre-processing (Table 39b), eight threads were faster for Faster R-CNN (thai_lan 4.47 versus 6.77 s per frame), while four threads remained the fastest for DeepForest and YOLO26n; each model is therefore reported at its fastest setting.",
  "Thêm vào chú thích Bảng 29: “(early-stopping baselines, original pre-processing)”."));
body.push(...E("63", "Chương V mục 3.5, sau đoạn “Container image and continuous integration”",
  null,
  "Self-contained demo image. Dockerfile.demo builds an image that already contains the INT8 detector, the INT8 leaf classifier and the demo videos, so it can be copied to another machine with docker save / docker load and started with a single docker run command, without mounting any folder (commands in README.md, Appendix A)."));

body.push(...E("64", "Chương VI mục 1.1, đoạn mở đầu",
  "Table 30 recalls the training set-up of the three final models and Table 31 gives the final comparison over three seeds. The test set has 100 thai_lan images and 38 AAA frames with 3,379 boxes.",
  "Table 30 recalls the training set-up of the three final models and Table 31 gives the final comparison over three seeds. All three detectors share the same pre-processing (that of YOLO26n), the same budget of 40 epochs without early stopping, the same last-checkpoint rule and the same post-processing (protocol_v6); they differ only in architecture and in each model’s own optimiser, learning rate and augmentation. The baselines trained with the original recipe of Fu et al. [1] (early stopping, 512 px tiles) are reported in Section 1.2 for comparison with the paper. The test set has 100 thai_lan images and 38 AAA frames with 3,379 boxes."));
body.push(H2(`S${++N}. Trang 64 – Bảng 30 mới (thay toàn bộ Bảng 30)`));
EDITS.push([String(N), "64", "Bảng 30 mới"]);
body.push(P("Table 30: Set-up of the final detection models (split v6)", { run: { italics: true } }));
body.push(...t30);
body.push(H2(`S${++N}. Trang 64–65 – Bảng 31 mới (thay toàn bộ Bảng 31)`));
EDITS.push([String(N), "64–65", "Bảng 31 mới"]);
body.push(P("Table 31: Final detection comparison (split v6, test, mean ± std over 3 seeds; best in bold)", { run: { italics: true } }));
body.push(...t31);
body.push(H2(`S${++N}. Trang 65 – Bảng 32 mới (thay các hàng Faster R-CNN và DeepForest)`));
EDITS.push([String(N), "65", "Bảng 32: hàng baseline mới"]);
body.push(P("Table 32: Final detection results per seed (split v6, test). Hàng YOLO26n giữ nguyên; số baseline cũ (#24–#30) vẫn nằm ở Phụ lục B.", { run: { italics: true } }));
body.push(...t32);
body.push(...E("64–66", "Chương VI mục 1.1, toàn bộ các ý “Analysis.” (từ “YOLO26n counts best…” tới “Validation does not predict AAA well.”)",
  "Các ý cũ: “YOLO26n counts best and most consistently…”, “Faster R-CNN detects best but counts less reliably…”, “DeepForest is best on near view but worst on far view…”, “No model is best on every metric…”, “Far view remains the hard case… upper bounds… blind rating… still pending.”",
  [
    "• YOLO26n and DeepForest count equally well. Test MAE 2.039 ± 0.086 versus 1.971 ± 0.334: the difference (0.07) is smaller than the seed variation of DeepForest; on AAA 4.36 versus 4.28 and F1 0.850 versus 0.843. On validation YOLO26n is better (1.145 versus 1.241). The data do not show that either model counts better.",
    "• YOLO26n is the cheapest and most stable. It has about three times the T4 throughput of DeepForest (2.06 versus 0.67 images/s) with about four times less GPU memory (133 versus 503 MB); on the laptop CPU with INT8 it is 5–7 times faster than DeepForest and 7–13 times faster than Faster R-CNN (Table 39b). Its MAE varies less between seeds (± 0.09 versus ± 0.33 for DeepForest).",
    "• YOLO26n has the best detection quality: the highest F1 (0.850) and mAP50 (0.867). Faster R-CNN has the highest precision (0.909); mAP50:95 is equal for the two (0.396 versus 0.394).",
    "• Faster R-CNN is best on near view but under-counts far view. Its thai_lan MAE is the lowest (0.987), but it misses many AAA trees in all three seeds (MAE 10.84 ± 0.66, bias −10.5, recall 0.794). Its YouTube threshold selected on validation is already at the bottom of the grid (0.01–0.02), so the missing trees cannot be recovered by the threshold; Section 1.2 traces them to the RoI classification head.",
    "• No model is best on every metric. YOLO26n is selected because it reaches the counting accuracy of the best baseline at a much lower cost, not because it wins every metric.",
    "• Far view remains the hard case. AAA errors are about four times the near-view errors for YOLO26n and DeepForest (4.36 versus 1.16; 4.28 versus 1.09) and eleven times for Faster R-CNN (10.84 versus 0.99). The AAA labels were completed and every model-suggested box was reviewed by a person, so false positives on AAA are model errors (banana plants, blurred crowns at the border, extra boxes beside counted trees).",
    "• Validation does not predict AAA well. (giữ nguyên đoạn cũ)",
    "• Limitation of the choice. The YOLO-style baseline runs were trained and their test results were read (08–09/12) before the team chose them as the main baselines (11/12). The reason for the choice is a same-condition comparison (same pre-processing, budget and checkpoint rule for all three models), not the test numbers; this order is reported here as a deviation.",
  ],
  "Hai ý cũ “Faster R-CNN detects best but counts less reliably…” và “DeepForest is best on near view but worst on far view…” chuyển sang mục 1.2, thêm vào đầu câu “With the original recipe (early stopping),”."));
body.push(...E("66", "Chương VI mục 1.1, đoạn “Reproducibility.”",
  null,
  "Thêm vào cuối đoạn: “For the YOLO-style Faster R-CNN, the interrupted Kaggle run #38 and the AWS run #46 of the same seed differ by 0.008 in validation mAP50 per epoch on average (at most 0.029).”",
  "Đoạn “Configuration A versus B” giữ nguyên."));
body.push(...E("67", "Chương VI mục 1.2: tiêu đề và đoạn mở đầu",
  "1.2 Supplementary baseline runs: same training budget and YOLO-style pre-processing — After the final table had been read, two follow-up experiments (08–09/12, runs #35–#47) tested whether the baselines were disadvantaged by their training budget or by the pre-processing taken from the paper. Because they were run after the test set had been read, they do not replace Table 31; they are reported so that the question “would the baselines win with the same budget or the same tiling as YOLO26n?” has an answer.",
  "1.2 Reference baselines: original recipe (early stopping) and 40-epoch runs — The baselines were first trained with the recipe of Fu et al. [1] (early stopping, best checkpoint, 512 px tiles with overlap 0.25, no CLAHE; runs #24–#30) and scored with protocol_v6; these runs reproduce the paper and were the final table until 11/12 (test MAE 2.638 ± 1.345 for Faster R-CNN and 2.754 ± 0.550 for DeepForest). Two follow-up experiments (08–09/12, runs #35–#47) then tested whether the baselines were disadvantaged by their training budget or by the pre-processing taken from the paper: 40 epochs (e40) and 40 epochs with YOLO-style pre-processing (yoloprep). On 11/12 the team chose the yoloprep runs as the main baselines (Table 31), so that all three models are compared under the same conditions; this choice was made after their test results had been read (Section 1.1).",
  "Phần sau (ba tiêu chí val, mô tả e40/yoloprep, Scoring) giữ nguyên."));
body.push(...E("67–68", "Bảng 33: chú thích và nhãn hàng",
  "Table 33: Supplementary baseline runs compared with the final models (…; run after the test set had been read). Hàng: “YOLO26n A (final)”, “Faster R-CNN v6 (early stopping, final)”, “DeepForest v6 (early stopping, final)”, “Faster R-CNN yoloprep”, “DeepForest yoloprep”.",
  "Table 33: Baseline variants compared with YOLO26n (split v6, protocol_v6, mean ± std over 3 seeds). Hàng: “YOLO26n A (proposed)”, “Faster R-CNN v6 (early stopping, original recipe)”, “DeepForest v6 (early stopping, original recipe)”, “Faster R-CNN yoloprep (main baseline)”, “DeepForest yoloprep (main baseline)”.",
  "Số trong bảng giữ nguyên. Ở trang 68, ý “DeepForest benefits from YOLO-style pre-processing…”: đổi câu “Selection on validation would therefore still choose YOLO26n.” thành “On validation YOLO26n remains better (1.145 versus 1.24).”"));
body.push(...E("73", "Chương VI mục 1.5, sau Bảng 38 và đoạn giải thích",
  null,
  ["Table 38 refers to the early-stopping baselines. For the main baselines with YOLO-style pre-processing, Table 38b gives the same comparison. INT8 changes F1 and mAP50 by at most 0.007. The MAE changes (Faster R-CNN 3.81 → 4.18, DeepForest 2.35 → 2.06) come mainly from the thresholds re-selected on validation; the lower MAE of the INT8 DeepForest does not mean that INT8 is better. The near-view threshold of the INT8 DeepForest (0.60) is at the edge of the grid.",
    "Table 38b: FP32 → INT8 quality of the main baselines (seed 42, protocol_v6) — bảng ở dưới."],
  "Thêm vào chú thích Bảng 38: “(early-stopping baselines)”."));
body.push(...t38b);
body.push(...E("73–74", "Chương VI mục 1.5, sau Bảng 39 (thêm bảng tốc độ cho mô hình chính)",
  null,
  ["Table 39 was measured with the early-stopping baselines inside the video pipeline. Table 39b gives the time per frame of the full detection pipeline (CLAHE, tiling, inference and core_nms) for the three final models on six validation/test frames per source, after warm-up, with each model at its fastest number of threads. YOLO26n is 5–7 times faster than DeepForest and 7–13 times faster than Faster R-CNN. A first run, made while another container was running on the laptop, was about twice as slow for YOLO26n and was discarded.",
    "Table 39b: Seconds per frame of the final models (median of 6 frames per source; INT8, i7-1260P, batch 1) — bảng ở dưới."],
  "Thêm vào chú thích Bảng 39: “(early-stopping baselines, original pre-processing)”. Nguồn: outputs/cpu_int8_v6_yoloprep/bench_idle_20261211.csv."));
body.push(...t39b);
body.push(...E("75", "Chương VI mục 2.1, đoạn MRQ (tới hết câu về pre-processing)",
  "MRQ. Under the leakage-controlled split v6 and the frozen protocol_v6, YOLO26n counts coconut trees with the lowest and most stable error (2.039 ± 0.086 trees per image) among the three detectors, at about twice the GPU throughput … part of the baselines’ far-view gap is therefore due to their pre-processing.",
  "MRQ. Under the leakage-controlled split v6 and the frozen protocol_v6, with all detectors trained under the same pre-processing, budget and checkpoint rule, YOLO26n counts coconut trees as accurately as the best baseline (test MAE 2.039 ± 0.086 versus 1.971 ± 0.334 for DeepForest and 3.700 ± 0.251 for Faster R-CNN; validation MAE 1.145 versus 1.241 and 1.239) and has the highest F1 and mAP50, while being about three times faster than DeepForest on a T4 GPU and 5–13 times faster than the baselines on a laptop CPU with INT8 (0.12–0.70 s per frame, Table 39b). Hypothesis H1 is therefore supported for speed and stability; in counting accuracy YOLO26n is equivalent to, not better than, DeepForest. With the original recipe of the paper (Section 1.2) the baselines counted less accurately on far view, which shows that part of their far-view gap came from the pre-processing taken from the paper rather than from the architecture.",
  "Phần về leaf classification phía sau giữ nguyên."));
body.push(...E("76", "Chương VI mục thảo luận, ý “Label quality.”",
  "Every AAA box suggested by the model was reviewed by a person, so the remaining risk is coverage only (trees that the model did not suggest may still be missing) and the densest areas could not be labelled; far-view error is an upper bound and precision a lower bound.",
  "Every AAA box suggested by the model was reviewed by a person and wrong suggestions were deleted, so the v6 ground truth of AAA is treated as complete and false positives on AAA are model errors.",
  "Câu sau (“Banana plants seen from above resemble coconuts. The convention for crowns…”) giữ nguyên."));
body.push(...E("79", "Chương VII, kết luận 2",
  "2. YOLO26n has the lowest mean MAE and is the most stable counter, at the lowest cost. … (Chapter VI, Section 1.2).",
  "2. YOLO26n counts as accurately as the best baseline at a much lower cost. On split v6 under a frozen protocol and with the same pre-processing and training budget for all models, YOLO26n reached a test MAE of 2.039 ± 0.086 trees per image (DeepForest 1.971 ± 0.334, Faster R-CNN 3.700 ± 0.251), with the highest F1 (0.850) and mAP50 (0.867), about 2.06 images/s on a Tesla T4 (DeepForest 0.67) and 133 MB of GPU memory. Faster R-CNN is best on near view but under-counts the far-view video in every seed. With the original recipe of the paper the baselines reached 2.638 ± 1.345 (Faster R-CNN) and 2.754 ± 0.550 (DeepForest) (Chapter VI, Section 1.2)."));
body.push(...E("79", "Chương VII, kết luận 3",
  "3. Far view is the open problem. Errors on the far-view test video (4.4–7.6 trees per frame, an upper bound) are four to eight times those on near view (0.9–1.2).",
  "3. Far view is the open problem. Errors on the far-view test video (4.3–10.8 trees per frame) are about four times (YOLO26n, DeepForest) to eleven times (Faster R-CNN) those on near view (1.0–1.2)."));
body.push(...E("79", "Chương VII, kết luận 5",
  "5. CPU deployment is feasible. INT8 quantisation changed F1 and mAP50 by at most 0.005; YOLO26n processes a 4K detection keyframe in 0.37–0.46 s on an Intel i7-1260P, 1.5–18 times faster than the baselines depending on the mode; the INT8 classifier needs 44 ms per 1024 px image.",
  "5. CPU deployment is feasible. INT8 quantisation changed F1 and mAP50 by at most 0.007; on an Intel i7-1260P YOLO26n processes a 4K detection keyframe of the video demo in 0.37–0.46 s and a frame of the test sources in 0.12–0.70 s, 5–7 times faster than DeepForest and 7–13 times faster than Faster R-CNN with the same pre-processing; the INT8 classifier needs 44 ms per 1024 px image.",
  "Đoạn ngay sau danh sách: đổi “(YOLO26n is at least as accurate in counting and much cheaper)” thành “(YOLO26n counts as accurately as the best baseline and is much cheaper)”."));
body.push(...E("80", "Chương VII, Limitations ý (ii)",
  "(ii) Dense areas could not be labelled tree by tree and every model-suggested AAA box was reviewed by a person, but trees the model did not suggest may still be missing; far-view errors are upper bounds.",
  "(ii) The main baselines with YOLO-style pre-processing were chosen after their test results had been read; the choice rests on equal training conditions, not on the test numbers."));

body.push(H2(`S${++N}. Hình và mục lục`));
EDITS.push([String(N), "8–9, 62–74", "Hình 19–22, 25–26, mục lục bảng/hình"]);
body.push(LI("**Figure 20** (MAE / F1 / mAP50, 3 seed): thay bằng outputs/final_protocol_v6/comparison_yoloprep/fig20_final_detection.png. Chú thích giữ nguyên."));
body.push(LI("**Figure 21** (MAE từng seed và theo nguồn): thay bằng outputs/final_protocol_v6/comparison_yoloprep/fig21_seed_domain.png (đã vẽ lại theo Bảng 32 mới; script tools/charts/capstone_fig21_yoloprep.py). Chú thích giữ nguyên: “Left: test MAE of each seed (line = mean). Right: MAE per domain (thai_lan near view vs. AAA far view)”."));
body.push(LI("**Figure 22** (throughput và bộ nhớ GPU trên T4): thay bằng outputs/final_protocol_v6/comparison_yoloprep/fig22_t4_throughput_memory.png. Faster R-CNN tiền xử lý YOLO train trên AWS nên chưa đo T4, hình ghi “not measured”. Chú thích mới: “Throughput and peak GPU memory of the full pipelines on Tesla T4 (Faster R-CNN with YOLO-style pre-processing was trained on AWS and not measured on T4)”."));
body.push(LI("**Figure 25** (FP32 so với INT8, seed 42): thay bằng outputs/final_protocol_v6/comparison_yoloprep/fig25_int8_seed42.png. Chú thích giữ nguyên."));
body.push(LI("**Figure 19** (số luồng) và **Figure 26** (4 thành phần, video 4K) chưa có số đo mới cho baseline chính: giữ hình cũ, thêm vào chú thích “(early-stopping baselines, original pre-processing)”."));
body.push(LI("Script vẽ: tools/charts/capstone_figs_yoloprep.py (Hình 20, 22, 25) và capstone_fig21_yoloprep.py (Hình 21)."));
body.push(LI("Sau khi sửa: cập nhật danh mục bảng (trang 8–9) cho Bảng 30–33, thêm 38b, 39b; danh mục hình cho Hình 20–22; kiểm lại số trang trong mục lục."));

body.push(H1("3. Chỗ nhóm phải tự điền (tôi không có dữ kiện)"));
body.push(...T(["Trang", "Chỗ trống / việc", "Gợi ý"], [
  ["17", "[check both names against the registration form]", "Đối chiếu tên với đơn đăng ký đề tài."],
  ["28", "Bảng 10 hàng 11: “plagiarism check pending”", "Ghi kết quả kiểm tra đạo văn (công cụ, tỉ lệ) hoặc ngày dự kiến."],
  ["36, 85, 87", "[source URLs to be added in Appendix A], [list of URLs], [list of URLs to be added]", "Link các video YouTube dùng làm dữ liệu UAV; thêm link Pexels của 3 video demo."],
  ["44", "[explain the step from 421 to 85 old healthy train images]", "Nhóm (người gán nhãn) giải thích. Tôi không có số 421 trong ghi chép."],
  ["78", "[optional: one paragraph per member]", "Mỗi thành viên một đoạn, hoặc xóa chỗ trống."],
  ["85", "[storage URL (Hugging Face / Google Drive)]", "Link nơi lưu checkpoint và dữ liệu đã xử lý; đây cũng là mục bắt buộc trong danh sách hồ sơ nộp."],
], [12, 48, 40]));
body.push(P("**Hồ sơ nộp còn thiếu** (đối chiếu file “Chuyên ngành AI_Tài liệu cần nộp.pdf”, không thuộc báo cáo): giấy tờ hành chính (đơn đăng ký, biên bản review, biên bản họp, email), slide bảo vệ, video cài đặt/demo, link lưu dữ liệu."));

// overview table
const ov = T(["#", "Trang", "Nội dung"], EDITS, [6, 14, 80]);
body.splice(overviewIdx, 0, ...ov);

const doc = new Document({
  styles: {
    default: { document: { run: { font: FONT, size: 21 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 34, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 0, after: 200 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 28, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 280, after: 140 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 22, bold: true, color: "2F5496" }, paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "b", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 500, hanging: 260 } } } }] }] },
  sections: [{
    properties: { page: { margin: { top: 1440, bottom: 1440, left: 1134, right: 1134 } } },
    headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ text: "Danh sách sửa Capstone Final Report – 11/12/2026", size: 16, color: "808080" })] })] }) },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: ["Trang ", PageNumber.CURRENT, " / ", PageNumber.TOTAL_PAGES], size: 16, color: "808080" })] })] }) },
    children: body,
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(OUT, b); console.log("written", OUT, EDITS.length, "items"); });
