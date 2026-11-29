module.exports = (h) => {
  const { P, B, H1, H1n, H2, H3, NOTE, T, GAP, Paragraph, TextRun, HeadingLevel, AlignmentType, FONT, Table } = h;
  const C = [];
  const add = (...xs) => xs.forEach((x) => { C.push(x); if (x instanceof Table) C.push(GAP()); });
  const DR = require("./detruns.js")(h, add);
  const VER = (o) => {
    if (o.goal) add(P("**Mục tiêu:** " + o.goal));
    if (o.how) { add(P("**Cách làm:**")); o.how.forEach((x) => add(B(x))); }
    if (o.res) { add(P("**Kết quả / số liệu:**")); o.res.forEach((x) => add(typeof x === "string" ? B(x) : x)); }
    if (o.prob) { add(P("**Vấn đề phát hiện:**")); o.prob.forEach((x) => add(B(x))); }
    if (o.next) { add(P("**Quyết định tiếp theo và lý do:**")); o.next.forEach((x) => add(B(x))); }
  };

  add(
    new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun({ text: "BÁO CÁO CHI TIẾT QUÁ TRÌNH THỰC NGHIỆM", font: FONT })], alignment: AlignmentType.CENTER }),
    P("**Phát hiện, đếm cây dừa từ ảnh UAV (detection) và phân loại lá dừa healthy/diseased (classification)**", { align: AlignmentType.CENTER }),
    P("Từng phiên bản dữ liệu, từng phiên bản mô hình, từng thay đổi cách đánh giá: đã làm gì, vì sao, kết quả ra sao, và vì sao dẫn tới bước tiếp theo. Cập nhật 28/11/2026.", { align: AlignmentType.CENTER }),
    GAP(),
  );
  add(H2("Cách đọc báo cáo"));
  add(B("Báo cáo đi theo **dòng thời gian**. Mỗi phiên bản được trình bày theo cùng một khung: **Mục tiêu → Cách làm → Kết quả/số liệu → Vấn đề phát hiện → Quyết định tiếp theo và lý do**. Nhờ vậy người đọc thấy được chuỗi nguyên nhân dẫn từ phiên bản này sang phiên bản sau."));
  add(B("**Mọi số liệu** lấy từ file kết quả (`coconut_detection/outputs/`), file cấu hình và tài liệu trong `docs/`. Chỗ nào tài liệu không ghi lý do thì báo cáo nói rõ là \"không được ghi lại\", không đoán thay."));
  add(B("**Số của các phiên bản khác nhau không so trực tiếp được** nếu tập test hoặc nhãn khác nhau. Mỗi bảng ghi rõ thuộc phiên bản nào."));
  add(B("Số box của các bản chia v4/v5/v6 trong báo cáo được đếm từ **nhãn hiện tại**. Vì ảnh và nhãn là hardlink dùng chung với thư mục nguồn, mỗi lần sửa nhãn làm thay đổi cả bản chia cũ. Số box \"tại thời điểm Review 2\" (28/10) được ghi riêng."));
  add(B("Thuật ngữ (MAE, F1, mAP, macro-F1, AUC, tile, NMS, seed...) được giải thích ở **Phần C** cuối báo cáo."));

  add(H2("Mục lục"));
  [
    "Phần 0. Các chỉ số đánh giá: định nghĩa, cách tính, chỉ số nào dùng để chọn cái gì",
    "Phần A. Detection và đếm cây",
    "  A1. Bài toán và nguồn ảnh",
    "  A2. Các phiên bản dữ liệu: thô → v1 → v2 → v3 → v4 → v5 → v6",
    "  A3. Lịch sử nhãn: vì sao trước v6 nhãn bị thiếu, đã sửa thế nào",
    "  A4. Hạn chế của dữ liệu",
    "  A5. Toàn bộ 34 lần train detection (#1 → #34), đủ chỉ số; vì sao chọn 1 giai đoạn",
    "  A6. Cách đánh giá qua từng giai đoạn và vì sao ngày càng công bằng hơn",
    "  A7. Kết quả cuối (split v6) và cách đọc",
    "  A8. Giới hạn và nhật ký quyết định",
    "  A9. Triển khai trên CPU: INT8 và đo tốc độ (29/11)",
    "Phần B. Classification lá dừa",
    "  B1–B7. Dữ liệu, mô hình, đánh giá, kết quả nhãn cũ, chuyển sang nhãn mới, thử nghiệm data_v4, nhật ký quyết định",
    "  B8. YOLO26n-cls INT8 cho demo (29/11)",
    "  B9. Kết quả cuối data_v4: 3 mô hình × 3 seed (29/11)",
    "Phần D. Tổng hợp toàn bộ thử nghiệm và chỉ số (25/10 → 29/11)",
    "Phần C. Thuật ngữ và vị trí file",
  ].forEach((x) => add(P(x)));

  add(H1("PHẦN 0. CÁC CHỈ SỐ ĐÁNH GIÁ: ĐỊNH NGHĨA, CÁCH TÍNH, DÙNG Ở ĐÂU"));
  add(P("Mục này giải thích **từng chỉ số** xuất hiện trong báo cáo: công thức, cách code tính ra, và chỉ số nào được dùng để **chọn** (cấu hình, ngưỡng, checkpoint) so với chỉ số nào chỉ để **báo cáo**. Mọi mô hình trong cùng một bảng đều được chấm bằng đúng một bộ code."));

  add(H2("0.1 Detection: ghép hộp dự đoán với nhãn"));
  add(B("**IoU** (Intersection over Union) của hai hộp = diện tích phần giao / diện tích phần hợp. IoU = 1 là trùng khít, 0 là không chạm nhau."));
  add(B("**Ghép một-một, tham lam theo điểm** (`detection/evaluation/metrics.py`, hàm `match`): sắp các hộp dự đoán theo score giảm dần; mỗi hộp lấy hộp GT **chưa được ghép** có IoU cao nhất, nếu IoU ≥ **0,5** thì là **TP**. Hộp không ghép được là **FP**; hộp GT không được ghép là **FN**."));
  add(B("Hộp thứ hai nằm trên cùng một cây đã được ghép → **FP** (tức là đếm trùng bị phạt)."));
  add(B("GT là nhãn ở **độ phân giải gốc** của ảnh (không phải của tile), lưu ở `data/uav_v6/_eval`; mọi mô hình đưa hộp về tọa độ ảnh gốc trước khi chấm."));

  add(H2("0.2 Detection: chỉ số phát hiện"));
  add(T(["Chỉ số", "Công thức / cách tính", "Ý nghĩa", "Phụ thuộc ngưỡng conf?"], [
    ["Precision (P)", "TP / (TP + FP)", "Trong các hộp mô hình đưa ra, bao nhiêu phần là cây thật", "Có: tính ở ngưỡng conf đã chọn trên val"],
    ["Recall (R)", "TP / (TP + FN)", "Trong các cây thật, bao nhiêu phần được tìm ra", "Có"],
    ["F1", "2·P·R / (P + R)", "Cân bằng giữa thừa (FP) và sót (FN); một số duy nhất phạt cả hai", "Có"],
    ["mAP50", "pycocotools COCOeval: diện tích dưới đường Precision–Recall khi quét mọi ngưỡng conf, hộp đúng khi IoU ≥ 0,5. maxDets nâng lên 300 (ảnh far có > 100 cây)", "Chất lượng xếp hạng hộp, không phụ thuộc một ngưỡng cụ thể", "Không: dùng mọi hộp sau gộp (sàn score 0,01)"],
    ["mAP50:95", "Trung bình mAP ở 10 mức IoU 0,50; 0,55; …; 0,95", "Độ **khít** của hộp: hộp lệch một chút vẫn đạt mAP50 nhưng mất điểm ở đây", "Không"],
    ["P/R/F1 @ 0,5", "Như trên nhưng ở score cố định 0,5", "Chỉ dùng khi so với bài Fu 2026 (bài tính như vậy), ở Review 2", "Ngưỡng cố định 0,5"],
  ], [1.4, 3.4, 2.6, 1.6], 16));
  add(B("**Tính trên cả tập (\"all\")**: cộng dồn TP, FP, FN của mọi ảnh rồi mới tính P, R, F1 (không lấy trung bình từng ảnh). Theo nhóm (thai_lan, YouTube/AAA): làm như vậy nhưng chỉ trên ảnh của nhóm đó."));

  add(H2("0.3 Detection: chỉ số đếm"));
  add(P("**Số đếm dự đoán của một ảnh** = số hộp còn lại sau khi (1) gộp hộp trùng (core_nms IoU 0,3 ở v6) và (2) bỏ hộp có score < ngưỡng conf của nhóm ảnh đó. **Số đếm thật** = số hộp GT của ảnh. Với mỗi ảnh i: sai số eᵢ = đếm dự đoán − đếm thật."));
  add(T(["Chỉ số", "Công thức", "Ý nghĩa", "Dùng ở đâu"], [
    ["**MAE**", "trung bình |eᵢ| trên các ảnh", "Trung bình mỗi ảnh đếm lệch bao nhiêu cây. **Chỉ số chính của khóa luận**", "Báo cáo; chọn ngưỡng thai_lan"],
    ["RMSE", "√(trung bình eᵢ²)", "Như MAE nhưng phạt nặng ảnh sai nhiều (ảnh dày sai 15 cây nặng hơn 15 ảnh sai 1 cây)", "Báo cáo"],
    ["bias", "trung bình eᵢ (có dấu)", "Dương = đếm thừa, âm = đếm thiếu. MAE nhỏ nhưng bias lớn → lệch có hệ thống", "Báo cáo, chẩn đoán"],
    ["MAPE", "trung bình |eᵢ| / đếm thật × 100%, chỉ trên ảnh có ít nhất 1 cây", "Sai số tương đối; ảnh 0 cây bị loại khỏi mẫu số", "Báo cáo phụ"],
    ["Tỉ lệ đếm đúng", "tỉ lệ ảnh có eᵢ = 0", "Bao nhiêu ảnh đếm chính xác tuyệt đối", "Báo cáo phụ"],
    ["Lệch tổng", "|Σ dự đoán − Σ thật|", "Cách tính \"sai lệch đếm\" của Fu 2026", "Chỉ khi so với bài báo (Review 2)"],
  ], [1.4, 2.4, 3.4, 1.8], 16));
  add(B("Vì sao MAE là chỉ số chính mà không phải mAP: mục tiêu là **đếm cây**. Một mô hình có mAP cao vẫn có thể đếm sai nhiều (ví dụ Faster R-CNN v6: mAP50 cao nhất nhưng đếm thừa). Ngược lại MAE có thể \"đẹp giả\" khi lỗi thừa và lỗi sót triệt tiêu nhau → luôn báo kèm **F1, bias** để phát hiện trường hợp này."));

  add(H2("0.4 Detection: chỉ số tốc độ và tài nguyên"));
  add(B("Đo bằng `detection/evaluation/speed.py`: **cả pipeline** (đọc ảnh, CLAHE nếu có, cắt tile, chạy mô hình, gộp hộp), **batch 1**, khởi động 10 lần, đo **50 lần** trên các khung trải đều tập test (cả thai_lan và YouTube)."));
  add(B("**FPS (ảnh/s)** = 1 / thời gian trung bình mỗi khung; **latency** = thời gian mỗi khung (ms) = 1000 / FPS; **bộ nhớ GPU đỉnh** (MB) = `torch.cuda.max_memory_allocated`."));
  add(B("Bảng cuối đo trên **cùng loại GPU (Tesla T4 của Kaggle)**; mỗi mô hình cắt tile theo cấu hình của nó (nên thời gian gồm cả số tile khác nhau). Số CPU ở Review 2 đo trên laptop i7-1260P. Không tuyên bố \"real-time\" vì chưa định nghĩa ngưỡng và chưa đo trên thiết bị triển khai."));

  add(H2("0.5 Classification: chỉ số"));
  add(P("Lớp \"dương\" khi tính ngưỡng là **healthy**. Mô hình cho ra xác suất P(healthy) cho mỗi ảnh. Dự đoán healthy khi P(healthy) ≥ t."));
  add(T(["Chỉ số", "Cách tính", "Ý nghĩa", "Dùng ở đâu"], [
    ["Accuracy", "số ảnh đoán đúng / tổng số ảnh", "Dễ hiểu nhưng **bị lớp đông lấn át**: ở data_v4 val (207 diseased / 38 healthy), đoán toàn diseased đã đạt 0,845", "Báo cáo kèm, không dùng để chọn"],
    ["Precision, Recall, F1 từng lớp", "như detection nhưng đơn vị là ảnh: ví dụ recall healthy = số ảnh healthy đoán đúng / số ảnh healthy", "Recall healthy cho biết bao nhiêu lá khỏe bị nhận nhầm là bệnh", "Báo cáo"],
    ["**macro-F1**", "trung bình cộng F1 của lớp healthy và F1 của lớp diseased (scikit-learn, average=\"macro\")", "Mỗi lớp nặng như nhau → không bị lớp đông lấn át. **Chỉ số chính**", "Báo cáo; chọn ngưỡng t; từ data_v4: chọn checkpoint và dừng sớm của YOLO26n-cls"],
    ["Ma trận nhầm lẫn", "bảng 2×2: thật (hàng) × dự đoán (cột)", "Thấy rõ loại lỗi nào nhiều", "Báo cáo (`figuressplit_report.json"],
    ["Kiểm tra bản chia v2, v3", "coconut_detection/outputs/qa/uav_v2_split_audit.json, uav_v3_split_audit.json"],
    ["Cấu hình mô hình detection", "coconut_detection/detection/configs/models/ (p_yolo26n*.yaml, d1_*, d2_*)"],
    ["Báo cáo Review 2", "docs/bao_cao_review2.md"],
    ["Tài liệu dữ liệu", "docs/uav_clean_v1.md, uav_split_v2.md, leaf_dedup.md, leaf_group_split.md, leaf_split_v2.md, baseline_selection.md, baseline_decision.md"],
    ["Classification", "coconut_detection/outputs/final_evaluation_clahe_once/, outputs/analysis/cls_relabel_check/, outputs/analysis/cls_v4_pilot/"],
  ], [2.6, 6.4], 16));
  return C;
};
