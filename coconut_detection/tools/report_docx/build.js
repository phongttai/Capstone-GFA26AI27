const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, ShadingType,
  AlignmentType, HeadingLevel, LevelFormat, BorderStyle, PageNumber, Footer, Header,
} = require("docx");

const W = 9026;
const FONT = "Arial";

function runs(text, base = {}) {
  return text.split("**").map((t, i) => new TextRun({ text: t, bold: i % 2 === 1 || base.bold, italics: base.italics, size: base.size, font: FONT, color: base.color }));
}
const P = (t, o = {}) => new Paragraph({ children: runs(t, o), spacing: { after: 120 }, alignment: o.align });
const B = (t, lvl = 0) => new Paragraph({ children: runs(t), numbering: { reference: "bul", level: lvl }, spacing: { after: 60 } });
const N = (t) => new Paragraph({ children: runs(t), numbering: { reference: "num", level: 0 }, spacing: { after: 60 } });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, font: FONT })], pageBreakBefore: true });
const H1n = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, font: FONT })] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: t, font: FONT })] });
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun({ text: t, font: FONT })] });
const NOTE = (t) => new Paragraph({ children: runs(t, { italics: true, size: 19, color: "555555" }), spacing: { after: 160 } });
const border = { style: BorderStyle.SINGLE, size: 4, color: "BBBBBB" };
const borders = { top: border, bottom: border, left: border, right: border };

function T(head, rows, prop, size = 17) {
  const s = prop.reduce((a, b) => a + b, 0);
  const cw = prop.map((p) => Math.floor((p / s) * W));
  cw[cw.length - 1] += W - cw.reduce((a, b) => a + b, 0);
  const cell = (txt, i, hdr) => new TableCell({
    width: { size: cw[i], type: WidthType.DXA }, borders,
    shading: hdr ? { fill: "E8EEF4", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 80, right: 80 },
    children: String(txt).split("\n").map((line) => new Paragraph({ children: runs(line, { bold: hdr, size }) })),
  });
  return new Table({
    width: { size: W, type: WidthType.DXA }, columnWidths: cw,
    rows: [new TableRow({ tableHeader: true, children: head.map((h, i) => cell(h, i, true)) }),
      ...rows.map((r) => new TableRow({ children: r.map((c, i) => cell(c, i, false)) }))],
  });
}
const GAP = () => new Paragraph({ children: [], spacing: { after: 80 } });

const C = [];
const add = (...xs) => xs.forEach((x) => { C.push(x); if (x instanceof Table) C.push(GAP()); });

add(
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun({ text: "BÁO CÁO TỔNG HỢP THỰC NGHIỆM", font: FONT })], alignment: AlignmentType.CENTER }),
  P("**Phát hiện, đếm cây dừa từ ảnh UAV (detection) và phân loại lá dừa healthy/diseased (classification)**", { align: AlignmentType.CENTER }),
  P("Từ dữ liệu thô và lần huấn luyện đầu tiên tới ngày 28/11/2026, gồm cả mô hình baseline lẫn mô hình đề xuất", { align: AlignmentType.CENTER }),
  GAP(),
  H2("Báo cáo này viết thế nào"),
  B("**Số liệu** đều lấy từ file kết quả trong thư mục `coconut_detection/outputs/` và tài liệu trong `docs/`. Không có số nào tự điền. Chỗ nào chưa có kết quả thì ghi rõ là \"đang chạy\" hoặc \"chưa làm\"."),
  B("**Thứ tự:** mỗi nhánh (A: detection, B: classification) đi theo dòng thời gian: dữ liệu → mô hình và cấu hình → cách đánh giá → kết quả từng giai đoạn → quyết định và lý do → giới hạn."),
  B("**Số của các giai đoạn khác nhau không so trực tiếp được với nhau**, vì dữ liệu, cách chia hoặc nhãn đã đổi giữa các giai đoạn. Mỗi bảng ghi rõ nó thuộc giai đoạn nào."),
  B("**Kết quả chính thức của khóa luận:** detection là bảng split v6 (mục A6). Classification đang làm lại trên data_v4 (nhãn mới), nên số cuối chưa có (mục B6)."),
  B("Phần cuối có bảng thuật ngữ (mục C) cho người chưa quen các chỉ số."),
);

add(H1n("Tóm tắt nhanh"));
add(T(["Nhánh", "Trạng thái", "Kết quả chính (tập test)", "Ghi chú"], [
  ["Detection + đếm\n(split v6, 3 seed)", "Đã xong, đã chấm test một lần theo giao thức đóng băng",
    "YOLO26n: MAE 2,04 ± 0,09 cây/ảnh, F1 0,850, mAP50 0,867, 2,06 ảnh/s (T4)\nFaster R-CNN: MAE 2,64 ± 1,35, F1 0,863, mAP50 0,892, 1,05 ảnh/s\nDeepForest: MAE 2,75 ± 0,55, F1 0,813, mAP50 0,821, 0,95 ảnh/s",
    "YOLO26n đếm đúng nhất, ổn định nhất giữa các seed và nhanh nhất. Faster R-CNN có F1/mAP cao nhất nhưng đếm thừa và dao động lớn giữa seed."],
  ["Classification\n(nhãn cũ v2_2, 3 seed)", "Đã xong, nhưng nhãn cũ có tiêu chí không rõ",
    "macro-F1 (ngưỡng chọn trên val): EfficientNetV2-S 0,802; ConvNeXt-Tiny 0,780; YOLO26n-cls 0,779",
    "Phân tích lỗi cho thấy nhãn healthy nhiễu; người gán nhãn xác nhận tiêu chí cũ không rõ."],
  ["Classification\n(nhãn mới data_v4)", "Đang làm: thử độ phân giải 224 / 512 px với YOLO26n-cls",
    "Chưa có số test. Bản thử đầu (224 px, công thức cũ) chỉ đạt val macro-F1 0,65",
    "Đã tìm ra 3 lỗi pipeline và đổi công thức train; 2 bản thử mới đang chạy."],
], [1.3, 1.6, 3.4, 2.6]));

add(H1("PHẦN A. PHÁT HIỆN VÀ ĐẾM CÂY DỪA (DETECTION)"));
add(H2("A1. Bài toán"));
add(P("Đầu vào là một ảnh (hoặc một khung hình video) chụp vườn dừa từ drone. Đầu ra là một hộp (bounding box) quanh mỗi tán dừa, và **số cây = số hộp sau hậu xử lý**. Chỉ có 1 lớp: `coconut_tree`. Vì mục tiêu là đếm, ngoài chỉ số phát hiện (P, R, F1, mAP) báo cáo luôn ưu tiên **sai số đếm MAE**."));

add(H2("A2. Dữ liệu: từ ảnh thô tới bản chia v6"));
add(H3("A2.1 Nguồn ảnh"));
add(T(["Nhóm", "Mô tả", "Kiểu ảnh", "Dùng ở bản cuối (v6)"], [
  ["thai_lan", "2 lượt bay cùng một tuyến trên vườn dừa (ảnh 3840×2160)", "Chụp gần, ~7,8 cây/ảnh, tán rất to (cạnh trung vị 855 px)", "Có: train / val / test chia theo dải ảnh liền nhau"],
  ["youtube_1", "Khung cắt từ 8 video drone: Images_1, 4, 5, 7, AAA, BBB, CCC, EEE (DDD bị bỏ)", "Chụp cao, tán nhỏ (cạnh trung vị 123 px), có video rất dày (BBB ~98 cây/khung)", "Images_4, EEE: chia theo đoạn khung; BBB, CCC: train; AAA: test; 1, 5, 7: bỏ"],
  ["chinese", "150 ảnh chụp màn hình, góc nghiêng", "Nhãn thiếu", "Không (đã bị loại khỏi thư mục nguồn)"],
  ["youtube_2", "Cảnh quay điện ảnh, có chân trời, chữ", "Nhãn rất thiếu (1–7 box/ảnh dù có hàng trăm cây)", "Không"],
], [1.1, 3, 2.6, 2.3]));
add(H3("A2.2 Kiểm tra và làm sạch (25–26/10)"));
add(B("2.235 ảnh thô, mỗi ảnh đúng 1 file nhãn YOLO. Không có dòng nhãn lỗi, tọa độ ngoài khung hay box trùng. Không có ảnh trùng tuyệt đối (SHA-256), nhưng **rất nhiều ảnh gần trùng** vì là khung video liên tiếp."));
add(B("Đánh giá trực quan từng nhóm: nhóm BBB, CCC, 1, 5, 7 chỉ được gán một phần số cây (cây xa, cây chồng lấp bị bỏ qua). youtube_2 và chinese nhãn thiếu nặng. DDD nghi là cọ dầu."));
add(B("**Vì sao không chia ngẫu nhiên theo ảnh:** ảnh liền nhau gần như giống hệt. Đo bằng DINOv2: nếu chia ngẫu nhiên, ảnh test giống ảnh train hơn hẳn mức bình thường, tức là **rò rỉ** (mô hình được \"xem trước\" đề thi)."));
add(H3("A2.3 Các bản chia đã dùng"));
add(T(["Bản chia", "Ngày", "Cách chia", "Số ảnh train / val / test", "Vì sao thay"], [
  ["v2 (đề xuất)", "26/10", "3 tầng: A (nhãn đủ) dùng mọi tập; B (nhãn một phần) chỉ train; C không dùng. thai chia 20 khối liên tục", "train_A 788 / val 201 / test 203", "Chưa dùng để train chính thức"],
  ["v4", "28/10 (Review 2)", "Mỗi chuỗi: train → bỏ 10 khung → val → bỏ 10 khung → test. 1.541 khung, 18.992 box", "1.243 / 149 / 149", "Sau này phát hiện rò rỉ ở thai_lan: val/test của lượt bay 2 chụp lại đúng chỗ đã có trong train của lượt 1"],
  ["v5", "26/11", "youtube chia **theo nguyên video** (4, BBB, EEE → train; CCC → val; AAA → test). thai_lan sắp lại để 2 lượt bay cùng chỗ nằm cạnh nhau rồi cắt dải: train 1–1102, val 1103–1276, test 1277–1376. Bỏ 1, 5, 7, DDD, chinese, youtube_2", "1.281 / 200 / 138", "Đã kiểm SIFT: không cặp ảnh gần trùng nào (≥ 30 điểm khớp) vắt qua ranh giới. Nhưng val YouTube chỉ có 1 video (CCC)"],
  ["**v6 (bản cuối)**", "27/11", "Như v5 cho thai_lan; youtube: Images_4 khung 0–17 train / 18–33 bỏ (vùng đệm) / 34–42 val; EEE 0–44 train / 45–66 đệm / 67–88 val; BBB, CCC train; AAA test", "**1.238 / 205 / 138**\nGT: val 2.505 box, test 3.379 box", "Đo SIFT: khung cách nhau 12–18 vẫn chung 57–73% số cây, nên cần vùng đệm ≥ 16–22 khung"],
], [1.1, 0.9, 3.4, 1.7, 2.6], 16));
add(NOTE("Số test của v4, v5, v6 không so trực tiếp được với nhau vì tập test khác nhau. Người dùng đã chốt: bảng kết quả cuối chỉ dùng v6."));
add(H3("A2.4 Bổ sung và sửa nhãn"));
add(B("**03/11 – gán bù tự động có kiểm tra:** mang box từ khung trước sang bằng phép biến đổi ảnh (SIFT + RANSAC) và thêm phát hiện của mô hình v4 (score ≥ 0,3), chỉ ở chỗ chưa có box. Thêm khoảng **2.800 box**: AAA 1.664→2.080, BBB 4.972→5.368, CCC 1.864→3.090, EEE 1.592→1.883, 4: 589→655, 1: 816→1.028, 5: 778→897, 7: 345→419. Rủi ro: mô hình tự xác nhận chính nó, nên khi rà soát phải dùng trọng số không tham gia gán bù."));
add(B("**26/11 – BBB:** người dùng sửa tay khung 27–40; box của khung 40 (141 box) được chiếu sang 49 khung còn lại, thêm 632 box. Độ khớp với box người dùng (IoU) 0,81–0,98."));
add(B("**27/11 – AAA (tập test):** 368 box gợi ý từ mô hình được ghi dưới một lớp tạm để **người dùng duyệt từng box** trong LabelImg; box sai bị xóa. GT test AAA sau duyệt: 2.520 box / 38 ảnh. Rủi ro còn lại: cây mà mô hình gợi ý bỏ sót thì không được gợi ý."));
add(B("Người dùng xác nhận: ở vùng tán chồng lấn quá dày của AAA, không thể gán từng cây bằng mắt; mô hình có thể đúng ở đó nhưng vẫn bị tính là FP. Vì vậy **sai số đếm ở AAA là cận trên** (lỗi thật có thể nhỏ hơn)."));
add(B("Mọi lần ghi nhãn đều sao lưu trước (`D:/KLTN/label_backup_*`)."));

add(H2("A3. Mô hình"));
add(T(["Vai trò", "Mô hình", "Pretrained", "Lý do chọn"], [
  ["Baseline 1", "Faster R-CNN R50-FPN (torchvision)", "COCO", "Detector hai giai đoạn kinh điển. Bài neo Fu et al. 2026 (Front. Plant Sci. 17, doi:10.3389/fpls.2026.1958828) đã chạy nó trên ảnh UAV rừng trồng"],
  ["Baseline 2", "DeepForest 2.1.0 (RetinaNet)", "`weecology/deepforest-tree` (ảnh rừng NEON, 10 cm)", "Detector tán cây có sẵn, cũng có trong Fu 2026. Dùng chế độ fine-tune"],
  ["Đề xuất", "YOLO26n (Ultralytics 8.4.190)", "COCO (`yolo26n.pt`)", "Nhẹ (2,5 M tham số), hướng tới suy luận nhanh trên thiết bị yếu"],
], [1, 2.2, 2.2, 3.6]));
add(B("Ban đầu baseline là EfficientDet; đổi sang Faster R-CNN + DeepForest ngày 27/10 vì thầy yêu cầu hai baseline bám theo **một** bài báo để tái hiện và so sánh."));

add(H2("A4. Cách đánh giá và quá trình thay đổi"));
add(P("Một mô hình phát hiện cho ra rất nhiều hộp kèm điểm tin cậy (score). Muốn đếm phải qua **hậu xử lý**: (1) gộp các hộp trùng nhau, nhất là khi ảnh được cắt thành nhiều mảnh (tile) chồng lên nhau; (2) bỏ hộp có score dưới một **ngưỡng conf**. Ngưỡng và cách gộp ảnh hưởng mạnh tới số đếm, nên **chỉ được chọn trên tập val**, rồi áp nguyên lên test."));
add(T(["Giai đoạn", "Cách gộp hộp", "Chọn ngưỡng conf", "Vấn đề phát hiện → sửa"], [
  ["Review 2 (v4)", "NMS / WBF, kèm `nmm_ios` của SAHI", "Một ngưỡng chung, theo MAE trên val", "`nmm_ios` gộp nhầm các tán sát nhau (MAE đẹp nhưng F1 ~0,5) → loại, chỉ dùng NMS / WBF"],
  ["10/11", "như trên", "như trên", "Lỗi CLAHE: lúc suy luận CLAHE áp riêng từng tile, khác lúc train → sửa để áp 1 lần cho cả ảnh rồi mới cắt"],
  ["26–27/11 (v5)", "Thêm `core_nms`: chỉ giữ hộp nằm ở vùng lõi của tile, rồi NMS IoU 0,3", "**Ngưỡng riêng cho từng nguồn** (thai_lan / YouTube)", "Hộp bị cắt ở mép tile tạo hộp thừa → lọc vùng lõi. Một ngưỡng chung bị thai_lan (đa số) kéo, hỏng phần YouTube"],
  ["**protocol_v6 (đóng băng)**", "core_nms, IoU 0,3", "Lưới 0,01–0,60; thai_lan theo MAE, YouTube theo F1; chọn trên val", "Bỏ quy tắc \"bỏ box chạm mép ảnh\": GT được vẽ cách mép ~11 px còn box mô hình chạm mép, nên quy tắc chỉ bỏ box mô hình (88/90 FN YouTube do quy tắc này)"],
], [1.4, 2.2, 2.2, 3.2], 16));
add(B("**Giao thức đóng băng** nghĩa là mọi quy tắc (cách gộp, lưới ngưỡng, tiêu chí chọn) được ghi vào file `detection/configs/evaluation/protocol_v6.yaml` **trước khi** đọc số test; test chỉ chấm **một lần**."));
add(B("Vì sao YouTube chọn theo F1 chứ không theo MAE: trên val, chọn theo MAE dẫn tới việc **bù cây bị sót bằng hộp sai** (số đếm đúng nhưng vì hai lỗi triệt tiêu nhau). F1 phạt cả hai loại lỗi."));
add(B("Tốc độ đo bằng `detection/evaluation/speed.py`: cả pipeline (đọc ảnh, cắt tile, mô hình, hậu xử lý), batch 1, khởi động 10 lần, đo 50 lần, trên GPU Tesla T4 của Kaggle."));

add(H2("A5. Kết quả theo từng giai đoạn"));
add(H3("A5.1 Review 2 – split v4, nhãn cũ (28/10)"));
add(T(["Mô hình", "Seed", "P", "R", "F1", "mAP50", "mAP50:95", "MAE", "bias"], [
  ["Faster R-CNN", "3", "0,783", "0,782", "0,782", "0,819", "0,429", "2,65 ± 0,22", "−0,01"],
  ["DeepForest", "2", "0,810", "0,843", "0,827", "0,866", "0,429", "3,38 ± 0,50", "+0,58"],
  ["YOLO26n V1", "1", "0,837", "0,720", "0,774", "0,828", "0,447", "3,68", "−1,97"],
  ["YOLO26n V2-A", "3", "0,804", "0,804", "0,804", "0,828", "0,411", "2,56 ± 0,15", "+0,01"],
], [2, 0.6, 0.8, 0.8, 0.8, 0.9, 1, 1.4, 0.8]));
add(P("**V1 → V2-A** (dựa trên lỗi của V1): V1 đếm thiếu ở ảnh thai (86% số cây sót nằm ở ảnh thai) vì ảnh 4K bị thu nhỏ 3,75 lần và augmentation mạnh cắt đôi tán to. V2-A: cắt ảnh thai thành tile 2048 → 1024 px, chồng 40%; augmentation nhẹ (mosaic ≤ 0,3); lặp ảnh far 2 lần. Kết quả MAE 3,68 → 2,56, bias −1,97 → +0,01. Hạn chế: gộp nhiều thay đổi cùng lúc, chưa tách đóng góp riêng."));
add(P("**So với bài Fu 2026** (rừng thông, không phải dừa, nên chỉ để tham chiếu): Faster R-CNN mAP50 81,9% (bài: 98,4% rừng thưa / 84,8% rừng dày); DeepForest 86,6% (bài: 84,8% / 57,0%). Kết quả gần mức \"rừng dày\" của bài, phù hợp vì ảnh dừa xa của mình rất dày."));
add(H3("A5.2 Sau sửa lỗi CLAHE – split v4 (10/11)"));
add(T(["Mô hình", "Seed", "F1", "mAP50", "MAE test", "MAPE"], [
  ["Faster R-CNN", "3", "0,782", "0,819", "2,651 ± 0,218", "22,3%"],
  ["DeepForest", "3", "0,827", "0,867", "3,347 ± 0,359", "25,8%"],
  ["YOLO26n m30 (v4)", "3", "0,808", "0,833", "2,555 ± 0,215", "24,5%"],
  ["YOLO26n m30 (v5 recipe)", "3", "0,811", "0,830", "2,564 ± 0,073", "28,0%"],
], [3, 0.7, 0.9, 0.9, 1.6, 1]));
add(H3("A5.3 Split v5 và giao thức đóng băng đầu tiên (26–27/11)"));
add(B("YOLO26n, giai đoạn 1 (đóng băng backbone), 3 seed: **test MAE 5,74 ± 0,93**, F1 0,810, mAP50 0,845. thai_lan MAE 1,34; **YouTube/AAA MAE 17,3, đếm thừa +17,3** (P 0,70, R 0,91)."));
add(B("Giai đoạn 2 (mở toàn mạng): val tốt hơn giai đoạn 1 không có ý nghĩa; theo giao thức MAE thì test AAA hỏng (MAE 57). → Giai đoạn 2 chỉ còn là thí nghiệm phụ."));
add(B("Nguyên nhân gốc đã kiểm: ở val CCC, 601/781 cây sót **không có hộp thô nào** ở score ≥ 0,01, tức mô hình không nhìn thấy cây (dừa thưa xen cây khác), không phải do bước gộp hộp."));
add(B("Phân tích FP ở AAA: phần lớn FP \"không có GT gần\" nằm ở 1/3 trên và nửa trái khung (vùng xa, tán dày chồng nhau); mẫu ngẫu nhiên cho thấy có cả **cây chuối** và box mờ ở mép, nên không phải mọi FP đều là dừa thiếu nhãn."));
add(B("Bài học ghi lại: kết luận \"giai đoạn 2 overfit\" ban đầu chỉ dựa vào xu hướng loss là thiếu; phải xem cả learning rate lúc dừng, `close_mosaic` chưa chạy và dao động mAP ±0,07 giữa các epoch."));

add(H2("A6. Kết quả cuối – split v6, protocol_v6 (27–28/11)"));
add(H3("A6.1 Cấu hình huấn luyện thực chạy"));
add(T(["", "YOLO26n (cấu hình A)", "Faster R-CNN R50-FPN", "DeepForest fine-tune"], [
  ["Số giai đoạn", "1 (đóng băng 11 lớp đầu)", "1", "1"],
  ["Epoch / dừng", "40 epoch cố định, dùng `last.pt`", "≤ 50, dừng sớm theo val mAP50 (patience 10), `best.ckpt`", "≤ 50, dừng sớm theo val loss (patience 10), `best.ckpt`"],
  ["Optimizer", "AdamW lr0 0,002", "SGD lr 0,005, warmup 1.000 bước", "SGD lr 0,001"],
  ["Ảnh vào", "Ảnh đã qua CLAHE. thai: cắt 2048 → 1024, chồng 0,4; YouTube tile 640 chồng 0,3 (EEE 0,5); Images_4 không cắt; đầu vào 1024", "tile 512, chồng 0,25 cho YouTube", "tile 512, chồng 0,25 cho YouTube"],
  ["Cân bằng nguồn", "YouTube lặp 2 lần; augmentation nhẹ (scale 0,5)", "theo công thức bài gốc", "theo công thức bài gốc"],
  ["Tất định (deterministic)", "Có", "Không (mặc định)", "Không (mặc định)"],
  ["Seed", "42, 43, 44", "42, 43, 44", "42, 43, 44"],
], [1.4, 2.6, 2.5, 2.5], 16));
add(P("**Chọn cấu hình YOLO A thay vì B** (2 giai đoạn 15 + 25 epoch): trên val, A đạt MAE 1,19 / F1 0,916, B đạt 1,16 / 0,918, tức ngang nhau. Người dùng chọn A vì đơn giản hơn. Theo quy tắc ghi trước, số epoch N lẽ ra là 16, nhưng MAE val dao động 1,12–1,30 giữa các checkpoint và train lại 16 epoch sẽ đổi lịch học, nên người dùng giữ 40 epoch (lệch quy tắc, cần nêu trong khóa luận). **Không dùng Optuna** ở v6."));
add(H3("A6.2 Bảng kết quả cuối (trung bình ± độ lệch chuẩn trên 3 seed)"));
add(T(["Chỉ số (test)", "YOLO26n (A)", "Faster R-CNN", "DeepForest"], [
  ["**MAE (cây/ảnh)** ↓", "**2,039 ± 0,086**", "2,638 ± 1,345", "2,754 ± 0,550"],
  ["RMSE ↓", "**3,32 ± 0,31**", "4,33 ± 2,40", "5,44 ± 1,81"],
  ["bias (dương = đếm thừa)", "−1,08 ± 0,50", "+1,27 ± 2,29", "−1,65 ± 1,14"],
  ["Precision", "**0,870**", "0,844", "0,843"],
  ["Recall", "0,831", "**0,885**", "0,785"],
  ["F1", "0,850 ± 0,002", "**0,863 ± 0,013**", "0,813 ± 0,012"],
  ["mAP50", "0,867", "**0,892**", "0,821"],
  ["mAP50:95", "0,394", "**0,413**", "0,341"],
  ["thai_lan: MAE / F1", "1,157 / 0,894", "0,990 / 0,901", "**0,903** / 0,899"],
  ["AAA (YouTube): MAE / F1", "**4,36 ± 0,61** / 0,835", "6,97 ± 4,74 / **0,850**", "7,62 ± 2,20 / 0,783"],
  ["Val: MAE / F1", "**1,145** / 0,915", "1,358 / 0,915", "1,237 / 0,909"],
  ["Tốc độ (ảnh/s, T4)", "**2,06**", "1,05", "0,95"],
  ["Bộ nhớ GPU đỉnh (MB)", "**133**", "699", "503"],
  ["Ngưỡng conf chọn trên val (thai | YT)", "0,59–0,60 | 0,33–0,47", "0,59–0,60 | 0,47–0,60", "0,37–0,53 | 0,41–0,57"],
], [2.6, 2.1, 2.1, 2.1]));
add(NOTE("Nguồn: outputs/final_protocol_v6/comparison/comparison.csv (và comparison.png). Test = 100 ảnh thai_lan + 38 khung video AAA. ↓ = càng nhỏ càng tốt. Số in đậm là tốt nhất ở hàng đó."));
add(H3("A6.3 Đọc kết quả"));
add(B("**YOLO26n đếm đúng nhất và ổn định nhất:** MAE thấp nhất, độ lệch giữa 3 seed rất nhỏ (± 0,09), nhanh gấp khoảng 2 lần và dùng ít bộ nhớ GPU hơn nhiều so với hai baseline."));
add(B("**Faster R-CNN phát hiện tốt nhất** (F1, mAP cao nhất) nhưng **đếm thừa** và **rất dao động giữa các seed** (MAE seed 42/43/44: 1,78 / 1,94 / 4,19). Lý do đã kiểm: checkpoint tốt nhất rơi rất sớm (epoch 1–4, khi learning rate còn đang warmup), nên số đếm nhạy với ngưỡng; và chạy lại cùng seed cho kết quả khác (GPU không tất định: bản chạy trùng seed 44 cho MAE 2,59 so với 4,19)."));
add(B("**DeepForest tốt nhất ở thai_lan** (MAE 0,90) nhưng kém nhất ở AAA."));
add(B("**YOLO và DeepForest tái lập được:** các bản chạy trùng seed (do kernel không hủy được) cho kết quả trùng khớp hoàn toàn."));
add(B("**Val YouTube không dự báo được AAA:** có seed tốt hơn trên val YouTube nhưng kém hơn trên AAA. Val YouTube chỉ có 31 khung của Images_4 và EEE, cảnh khác AAA."));
add(H3("A6.4 Giới hạn cần nêu trong khóa luận"));
add(B("Ngưỡng conf của YOLO (thai) và Faster R-CNN chạm **biên lưới 0,60**; không nới lưới sau khi đã đọc test."));
add(B("Mỗi mô hình dùng công thức và ngân sách huấn luyện riêng (YOLO 40 epoch cố định; baseline dừng sớm), cách cắt tile riêng, và mức tất định khác nhau."));
add(B("Test YouTube chỉ có **1 video (AAA, 38 khung)**; chỉ 3 seed, chưa làm kiểm định thống kê."));
add(B("GT của AAA thiếu ở vùng tán dày → sai số AAA là **cận trên**, precision/F1 ở AAA là **cận dưới**. Mô hình còn nhầm **cây chuối** (tán giống dừa nhìn từ trên cao)."));
add(B("Dữ liệu train lệch nguồn: thai_lan chiếm khoảng 72% số ảnh train; YouTube chỉ ~139 khung. Đây là nguyên nhân khả dĩ nhất khiến cảnh YouTube mới kém hơn (chưa kiểm chứng bằng thí nghiệm thêm dữ liệu)."));
add(B("Chấm mù chéo giữa 3 mô hình các FP ở AAA (120 mẫu) đã chuẩn bị (`outputs/analysis/aaa_fp_crossmodel/viewer/index.html`), **chưa chấm**."));
add(B("Tốc độ đo trên GPU T4 của Kaggle; tốc độ trên máy triển khai (CPU) của bản v6 chưa đo."));

add(H2("A7. Nhật ký quyết định – detection"));
add(T(["Ngày", "Quyết định", "Lý do", "Trạng thái"], [
  ["25/10", "Tập trung phát hiện và đếm cây dừa từ ảnh UAV", "Phạm vi cốt lõi của khóa luận", "Đã xác nhận"],
  ["27/10", "Baseline = Faster R-CNN + DeepForest (bỏ EfficientDet)", "Bám một bài (Fu 2026) để tái hiện", "Đã xác nhận"],
  ["28/10", "Chia theo chuỗi thời gian, chừa 10 khung (v4)", "Tránh rò rỉ khung liền nhau", "Thay bởi v5, v6"],
  ["03/11", "Gán bù nhãn có kiểm tra (+2.800 box); không bỏ dữ liệu", "Nhãn thiếu làm hỏng cả train lẫn đánh giá; người dùng không đồng ý bỏ dữ liệu", "Đã làm"],
  ["10/11", "Sửa lỗi CLAHE lúc suy luận", "Khớp với lúc train", "Đã làm"],
  ["26/11", "Split v5: YouTube chia theo video; thai sắp lại", "v4 rò rỉ ở thai_lan", "Thay bởi v6"],
  ["27/11", "Giao thức đóng băng; ngưỡng riêng theo nguồn; core_nms", "\"Đánh giá trung thực và tốt nhất\"; kiểm trên val", "Đã xác nhận"],
  ["27/11", "Split v6 có vùng đệm; bỏ quy tắc mép ảnh; YOLO cấu hình A, 40 epoch; không Optuna", "Đo SIFT; quy tắc mép chỉ phạt mô hình; A ≈ B trên val", "Đã xác nhận"],
  ["28/11", "Bảng cuối chỉ dùng v6; với bản chạy trùng seed dùng bản xong trước", "Quy tắc đặt trước khi xem kết quả", "Đã xác nhận"],
], [0.8, 3, 3.2, 1.2], 16));

add(H1("PHẦN B. PHÂN LOẠI LÁ DỪA HEALTHY / DISEASED (CLASSIFICATION)"));
add(H2("B1. Bài toán"));
add(P("Đầu vào là ảnh chụp cận lá dừa. Đầu ra là 1 trong 2 lớp: **healthy** (lá khỏe) hoặc **diseased** (lá có dấu hiệu bất thường). Nhãn là **nhãn của bộ dữ liệu** do người dùng gán, không phải chẩn đoán nông học đã được chuyên gia kiểm chứng. Dữ liệu lệch lớp nên báo cáo ưu tiên **macro-F1**, recall từng lớp và ma trận nhầm lẫn, không chỉ accuracy."));

add(H2("B2. Dữ liệu: từ bản chia gốc tới data_v4"));
add(T(["Bản", "Ngày", "Thay đổi", "Số ảnh (diseased / healthy)", "Vì sao"], [
  ["dataset_split (gốc)", "trước 26/10", "Chia ngẫu nhiên theo ảnh", "train 1.318 / 975, val 165 / 122, test 165 / 122", "—"],
  ["dataset_split_dedup", "26/10", "Chuyển ảnh gần trùng từ val/test về train", "val/test còn 108–125 ảnh", "72,5% ảnh val/test có \"ảnh anh em\" (cùng lá, chụp liền) ở train"],
  ["dataset_split_grouped", "26/10", "Chia lại theo nhóm phiên chụp (cùng độ phân giải, id gần nhau, DINOv2 giống nhau)", "train 2.293 / val 287 / test 287", "Rò rỉ id ±1 từ 91% xuống 0%. Nhưng phát hiện cấu trúc \"bản chụp lặp\": 3 khối id 1–758, 759–1.516, 1.517–2.273 chụp lại cùng lá"],
  ["v2 / v2_1", "26/10", "Người dùng duyệt tay 161 cụm ảnh nghi trùng/nhãn mâu thuẫn (đổi 54 nhãn, xóa 72 ảnh); gộp cả bản chụp lặp vào cùng nhóm", "2.795 ảnh", "94 cặp ảnh cùng lá mang nhãn khác nhau"],
  ["**v2_2**", "28/10", "Bỏ 86 ảnh 12.000×9.000 px", "train 1.279 / 910, val 157 / 110, test 158 / 95 (2.709 ảnh)", "Ảnh quá lớn, khác hẳn phần còn lại"],
  ["**data_v4**", "27–28/11", "Người dùng **gán lại toàn bộ theo tiêu chí mới**; ảnh không quyết được thì bỏ; thêm 55 ảnh healthy mới vào train", "train 1.614 / 140, val 207 / 38, test 202 / 21", "Tiêu chí cũ không rõ: lá có đốm vàng vẫn mang nhãn healthy (xem B5)"],
], [1.4, 0.8, 2.8, 2, 2.3], 16));
add(H3("B2.1 Kiểm tra data_v4"));
add(B("Cách chia giữ nguyên như v2_2 (không tạo rò rỉ mới), không có ảnh trùng tuyệt đối."));
add(B("Chuyển nhãn trên tập test (từ v2_2 sang data_v4): 60 ảnh healthy → diseased, 21 giữ healthy, 14 healthy bị bỏ; 142 diseased giữ nguyên, 16 diseased bị bỏ."));
add(B("**55 ảnh healthy mới** (xuất từ Roboflow, chụp 2 buổi 20/08/2025 và 05/02/2025) được người dùng duyệt rồi đưa vào train, đặt tên tiền tố `rf_`. Đã kiểm: không trùng ảnh cũ nào (độ giống ResNet50 cao nhất 0,944, các cặp xem bằng mắt đều là lá khác). Để toàn bộ ở train vì là ảnh chụp liên tiếp cùng lá (chia ra sẽ rò rỉ)."));
add(B("**Rủi ro:** healthy chỉ chiếm 8% train (lệch 11,5 : 1); test chỉ có 21 ảnh healthy (đoán sai 1 ảnh = lệch ~5% recall healthy). Ảnh `rf_` chụp cận trên nền đất, khác kiểu ảnh diseased → mô hình có thể học \"kiểu khung ảnh\" thay vì tình trạng lá."));

add(H2("B3. Mô hình và cấu hình"));
add(T(["", "ConvNeXt-Tiny (baseline 1)", "EfficientNetV2-S (baseline 2)", "YOLO26n-cls (đề xuất)"], [
  ["Pretrained", "ImageNet-1K (torchvision)", "ImageNet-1K (torchvision)", "ImageNet (`yolo26n-cls.pt`)"],
  ["Tham số / GFLOPs", "27,8 M / 8,91", "20,2 M / 5,70", "**1,5 M / 0,39**"],
  ["Ảnh vào", "224 × 224", "224 × 224", "224 × 224 (đang thử 512)"],
  ["Huấn luyện", "Giai đoạn 1: đóng băng backbone, Adam 1e-4; giai đoạn 2: mở toàn bộ, RMSprop 1e-5; ≤ 200 epoch/giai đoạn, patience 50", "như ConvNeXt", "2 giai đoạn (đóng băng 10 lớp, rồi mở toàn bộ, lr × 0,1), SGD lr0 0,01; augmentation mặc định Ultralytics"],
  ["Cân bằng lớp", "class weight nghịch tần suất", "như ConvNeXt", "như ConvNeXt"],
  ["Ngưỡng quyết định", "P(healthy) ≥ t, t chọn trên val theo macro-F1", "như ConvNeXt", "như ConvNeXt"],
  ["Seed", "0, 1, 2", "0, 1, 2", "0, 1, 2 (v2_2)"],
], [1.5, 2.6, 2, 2.9], 16));
add(B("Hai baseline theo đúng giao thức của **Richter & Kim 2025** (Sci. Rep. 15:18973, doi:10.1038/s41598-025-03235-w): ConvNeXt-Tiny xếp 1, EfficientNetV2-S xếp 2 về accuracy trung bình trên 18 bộ dữ liệu lá. Khác bài: thêm class weight, chia theo nhóm (bài chia ngẫu nhiên), PyTorch (bài dùng Keras), 3 seed (bài 5)."));
add(B("Trên v2_2, YOLO26n-cls dùng tham số do **Optuna** chọn. Từ 28/11 người dùng **bỏ hoàn toàn Optuna**; các bản chạy mới dùng tham số mặc định của Ultralytics."));

add(H2("B4. Kết quả trên v2_2 (nhãn cũ)"));
add(T(["Mô hình", "Accuracy", "macro-F1", "Recall healthy", "Precision healthy", "Recall diseased"], [
  ["ConvNeXt-Tiny", "0,796 ± 0,009", "0,780 ± 0,010", "0,702", "0,741", "0,852"],
  ["EfficientNetV2-S", "**0,813 ± 0,013**", "**0,802 ± 0,018**", "**0,779**", "0,741", "0,833"],
  ["YOLO26n-cls (Optuna)", "0,794 ± 0,016", "0,779 ± 0,022", "0,719", "0,731", "0,840"],
], [2.2, 1.5, 1.5, 1.3, 1.3, 1.3]));
add(NOTE("Test v2_2: 158 diseased / 95 healthy; 3 seed; ngưỡng chọn trên val. Chấm lại từ trọng số trên CPU (outputs/analysis/cls_relabel_check/metrics_summary.csv); lệch ≤ 0,003 so với số chấm trên Kaggle."));
add(B("**So với bài Richter & Kim** (accuracy trung bình 18 bộ dữ liệu ~88,7–88,8%): thấp hơn 8–10 điểm. Nguyên nhân có bằng chứng: chia theo nhóm (khó hơn, trung thực hơn chia ngẫu nhiên) và nhãn nhiễu. Bài không có bộ dữ liệu dừa nên số của bài chỉ để tham chiếu."));
add(B("**Ablation trên YOLO26n-cls:** chọn ngưỡng trên val tăng macro-F1 0,784 → 0,790 và recall healthy 0,670 → 0,744; tắt random erasing làm **giảm** macro-F1 (0,784 → 0,754) → giữ erasing; hai trial Optuna khác nhau cho kết quả ngang nhau."));
add(B("**Tốc độ trên CPU** (i7-1260P, 1 ảnh 224 px): YOLO26n-cls 22,6 ms (40,6 ảnh/s), ConvNeXt 63,1 ms, EfficientNetV2-S 99,2 ms. YOLO26n-cls nhanh hơn 2,8–4,4 lần với độ chính xác ngang nhau."));
add(H3("B4.1 Phân tích lỗi trên v2_2"));
add(B("Khoảng 73% lỗi là **healthy bị đoán diseased**, dù đã có class weight."));
add(B("29 ảnh test bị cả 2 mô hình khác nhau cùng đoán sai, gấp 2,6 lần mức nếu sai độc lập → lỗi gắn với ảnh/nhãn nhiều hơn là với mô hình. **Người gán nhãn xác nhận** tiêu chí cũ không rõ: lá có vàng/đốm thường bị coi là diseased, nhưng một số lá có đốm vàng vẫn mang nhãn healthy."));
add(B("Thử ghép detect + classify trên ảnh UAV: classifier học trên ảnh lá cận cảnh nên **lệch miền** khi dùng cho crop tán cây từ drone; Grad-CAM cho thấy trên crop UAV mô hình hay nhìn vào nền, cùng một cây đổi nhãn giữa các khung. Kết luận: chưa biết classifier có dùng được trên ảnh UAV không, cần nhãn tán cây UAV để đo."));

add(H2("B5. Chuyển sang nhãn mới (data_v4)"));
add(H3("B5.1 Mô hình cũ chấm bằng nhãn mới (chỉ chẩn đoán)"));
add(P("Ảnh val/test của data_v4 chính là ảnh của v2_2, chỉ đổi nhãn. Vì vậy có thể chấm lại 9 mô hình cũ (3 mô hình × 3 seed) bằng nhãn mới để biết mô hình cũ đã học gì."));
add(T(["Mô hình", "macro-F1 test, nhãn cũ", "macro-F1 test, nhãn mới (ngưỡng chọn lại trên val mới)", "Precision healthy, nhãn mới"], [
  ["ConvNeXt-Tiny", "0,780", "0,614 ± 0,025", "0,28"],
  ["EfficientNetV2-S", "0,802", "0,576 ± 0,023", "0,21"],
  ["YOLO26n-cls", "0,779", "0,563 ± 0,025", "0,19"],
], [2.2, 2, 3, 1.8]));
add(B("60 ảnh test đổi healthy → diseased được mô hình cũ cho P(healthy) trung bình 0,56–0,61, **gần bằng** 21 ảnh vẫn healthy (0,59–0,62). Mô hình cũ không phân biệt được hai nhóm này vì nó học theo tiêu chí cũ → **phải train lại toàn bộ** trên data_v4, và số trên data_v4 không so trực tiếp với v2_2."));
add(H3("B5.2 Lỗi pipeline tìm thấy và đã sửa"));
add(T(["Lỗi", "Hậu quả", "Cách sửa"], [
  ["Thư mục `reports/` (chứa file audit) trong mỗi split bị đọc thành một lớp", "Thành 3 lớp hoặc báo lỗi khi đọc dữ liệu", "Thư mục không có ảnh không được tính là lớp (`classification/data/image_folder.py`)"],
  ["Cache ảnh đã resize chỉ kiểm theo số ảnh mỗi lớp", "Đổi nhãn mà số ảnh không đổi thì dùng nhầm cache cũ", "Dùng tên dữ liệu mới `leaf_v4` → cache riêng"],
  ["Chọn `best.pt` và dừng sớm theo **top-1 accuracy** (mặc định Ultralytics: fitness = (top-1 + top-5)/2, với 2 lớp chính là top-1)", "Val lệch 207 : 38 nên đoán toàn diseased đã đạt 0,845 → checkpoint được chọn vì đoán lớp đông", "Callback mới: fitness = **val macro-F1** (`train.checkpoint_metric: macro_f1`)"],
], [3, 3, 3], 16));
add(H3("B5.3 Thử độ phân giải – lần 1 (224 px, công thức cũ, 1 seed)"));
add(P("Câu hỏi: đốm nhỏ và vệt vàng (dấu hiệu phân biệt theo tiêu chí mới) có bị mất khi thu ảnh 3.000–4.000 px về 224 px không? Thiết kế: YOLO26n-cls, chỉ khác độ phân giải (224 và 512), mỗi bản 1 seed, **chỉ đọc kết quả val**."));
add(T(["Checkpoint (bản 224 px)", "AUC val", "macro-F1 val", "Recall healthy val"], [
  ["`best.pt` (chọn theo top-1)", "0,780", "0,646 (ngưỡng val: 0,651)", "0,26 (10/38)"],
  ["Tất cả 22 checkpoint (mỗi 10 epoch, 2 giai đoạn)", "0,67 – 0,80", "0,48 – 0,65", "0,03 – 0,32"],
], [3.2, 1.4, 2.4, 2]));
add(B("**Mô hình gần như không tách được hai lớp**: dù chọn checkpoint hay ngưỡng nào, macro-F1 không vượt 0,65; AUC cao nhất 0,80."));
add(B("**Overfit ngay từ đầu:** val loss thấp nhất ở epoch 1 (0,48) rồi tăng lên 2,12, trong khi train loss xuống 0,03 → mô hình học thuộc 140 ảnh healthy. Trung vị P(healthy) của ảnh healthy trên val là 0,000 (tự tin sai)."));
add(B("Bản 512 px chạy theo công thức cũ được để chạy tiếp làm đối chiếu (AUC theo từng checkpoint)."));
add(H3("B5.4 Công thức mới cho data_v4 và lần thử 2 (đang chạy)"));
add(T(["", "Công thức cũ (từ v2_2)", "Công thức mới (người dùng chốt 28/11)"], [
  ["Số epoch", "≤ 200 mỗi giai đoạn", "**Tổng 50** = 25 + 25 (đóng băng, rồi mở toàn bộ)"],
  ["Patience (dừng sớm)", "50", "**5**"],
  ["Chọn checkpoint / dừng sớm theo", "top-1 accuracy", "**val macro-F1**"],
  ["Class weight", "balanced", "Giữ balanced, tính lại từ train data_v4: diseased 0,543, healthy 6,264"],
  ["Tham số khác", "Mặc định Ultralytics", "Giữ nguyên; không Optuna"],
  ["Lưu checkpoint", "best.pt, last.pt, mỗi 10 epoch", "Như cũ; chấm cả best.pt và last.pt trên val"],
], [2, 3, 4]));
add(B("Hai bản `cls_p_yolo26n_v4_r224_f1` (224 px) và `cls_p_yolo26n_v4_r512_f1` (512 px), seed 0, **đang chạy trên Kaggle**. Kết quả sẽ báo bằng AUC, macro-F1, recall healthy, epoch dừng; so sánh `best.pt` của giai đoạn 1 với kết quả cuối để quyết có cần 2 giai đoạn không."));
add(B("Chỉ 1 seed nên không đo được nhiễu giữa seed (tham khảo: 3 seed cũ trên v2_2 lệch nhau ~0,01 macro-F1). Người dùng sẽ quyết độ phân giải sau khi xem kết quả; ConvNeXt và EfficientNet chờ quyết định này."));
add(B("Minh bạch: khi đọc log của bản 224 lần 1, dòng tổng kết có in số test (macro-F1 0,62); số này **không** được dùng để chọn gì."));

add(H2("B6. Nhật ký quyết định – classification"));
add(T(["Ngày", "Quyết định", "Lý do", "Trạng thái"], [
  ["26/10", "Chia lại theo nhóm phiên chụp (v2), áp duyệt tay của người dùng", "Bản gốc rò rỉ (ảnh cùng lá ở cả train và test)", "Đã xác nhận"],
  ["27/10", "Baseline ConvNeXt-Tiny + EfficientNetV2-S theo Richter & Kim 2025", "Bài benchmark lá cây có giao thức rõ, đã đọc toàn văn", "Đã xác nhận"],
  ["28/10", "v2_2: bỏ 86 ảnh 12.000×9.000", "Quyết định của người dùng", "Đã xác nhận"],
  ["28/10", "Thêm class weight + chọn ngưỡng trên val", "Mô hình nghiêng về lớp đông", "Đã làm"],
  ["27–28/11", "Gán lại nhãn theo tiêu chí mới (data_v4); giữ bộ healthy ít nhưng sạch", "Nhãn healthy cũ nhiễu; nhãn nhiễu ở test làm số liệu vô nghĩa", "Đã xác nhận"],
  ["28/11", "Thêm 55 ảnh healthy (đã duyệt) vào train", "Tăng lớp healthy; đã kiểm không trùng ảnh cũ", "Đã làm"],
  ["28/11", "Bỏ hoàn toàn Optuna; thử 224 vs 512 px với 1 seed, chỉ YOLO26n-cls trước", "Tiết kiệm thời gian GPU; tham số Optuna chọn trên nhãn cũ", "Đã xác nhận"],
  ["28/11", "Tổng 50 epoch, patience 5, chọn checkpoint theo val macro-F1", "Val loss tốt nhất ở epoch 1; top-1 thưởng đoán lớp đông", "Đang chạy thử"],
], [0.9, 3.2, 3.4, 1.2], 16));

add(H1("PHẦN C. THUẬT NGỮ VÀ CÁCH ĐỌC SỐ"));
add(T(["Thuật ngữ", "Nghĩa"], [
  ["train / val / test", "Tập để học / tập để chọn cấu hình, ngưỡng, checkpoint / tập để chấm điểm cuối cùng. Test không được dùng để chọn bất cứ thứ gì."],
  ["Rò rỉ dữ liệu", "Ảnh gần giống nhau nằm ở cả train và test, khiến điểm test đẹp hơn thực tế."],
  ["Seed", "Hạt giống ngẫu nhiên. Chạy nhiều seed rồi báo trung bình ± độ lệch chuẩn để biết kết quả có ổn định không."],
  ["Epoch / patience", "Một lượt học hết tập train / số epoch liên tiếp không cải thiện thì dừng sớm."],
  ["Checkpoint (`best.pt`, `last.pt`)", "Trọng số lưu trong lúc train: bản tốt nhất theo một tiêu chí trên val / bản ở epoch cuối."],
  ["Tile (cắt mảnh)", "Cắt ảnh lớn thành các mảnh chồng lên nhau để cây nhỏ không bị mất khi thu ảnh."],
  ["NMS / core_nms", "Gộp các hộp trùng nhau trên cùng một cây; core_nms chỉ giữ hộp ở vùng lõi của tile trước khi gộp."],
  ["Ngưỡng conf", "Hộp có điểm tin cậy dưới ngưỡng thì bị bỏ. Ngưỡng cao → ít hộp sai nhưng sót nhiều."],
  ["Precision (P) / Recall (R)", "Trong các hộp (hoặc dự đoán) đưa ra, bao nhiêu phần đúng / trong các cây (hoặc ảnh) thật, bao nhiêu phần được tìm ra."],
  ["F1", "Trung bình điều hòa của P và R, phạt cả lỗi thừa lẫn lỗi sót."],
  ["mAP50 / mAP50:95", "Độ chính xác trung bình trên mọi ngưỡng conf; hộp đúng khi trùng GT ≥ 50% / trung bình trên các mức trùng 50–95% (đo độ khít của hộp)."],
  ["MAE / RMSE (đếm)", "Sai số đếm trung bình mỗi ảnh (cây/ảnh) / như MAE nhưng phạt nặng ảnh sai nhiều."],
  ["bias", "Trung bình (đếm được − đếm thật). Dương = đếm thừa, âm = đếm thiếu."],
  ["FP / FN", "Hộp sai (không có cây) / cây bị sót."],
  ["GT (ground truth)", "Nhãn người gán, coi là đáp án."],
  ["macro-F1", "Trung bình F1 của từng lớp, mỗi lớp nặng như nhau → không bị lớp đông lấn át."],
  ["AUC", "Khả năng xếp ảnh healthy cao hơn ảnh diseased, không phụ thuộc ngưỡng. 0,5 = đoán bừa, 1 = tách hoàn hảo."],
  ["Class weight", "Phạt lỗi ở lớp hiếm nặng hơn khi train để bù lệch lớp."],
  ["Giao thức đóng băng", "Mọi quy tắc đánh giá được ghi ra file trước khi xem số test; test chỉ chấm một lần."],
], [2.2, 6.8]));

add(H2("Vị trí file chính"));
add(T(["Nội dung", "Đường dẫn (trong coconut_detection/)"], [
  ["Bảng kết quả cuối detection v6", "outputs/final_protocol_v6/comparison/comparison.{csv,png}"],
  ["Giao thức đánh giá detection", "detection/configs/evaluation/protocol_v6.yaml, detection/scripts/score_protocol.py"],
  ["Cấu hình huấn luyện v6", "detection/configs/models/p_yolo26n_v6_{base,A}.yaml, d1_faster_rcnn_r50fpn_v6.yaml, d2_deepforest_finetune_v6.yaml"],
  ["Kết quả classification v2_2 + chấm lại nhãn mới", "outputs/final_evaluation_clahe_once/, outputs/analysis/cls_relabel_check/"],
  ["Thử độ phân giải classification", "classification/configs/models/p_yolo26n_cls_v4_r{224,512}.yaml, outputs/analysis/cls_v4_pilot/"],
  ["Tài liệu dữ liệu", "docs/uav_clean_v1.md, uav_split_v2.md, leaf_split_v2.md, leaf_group_split.md, baseline_*.md (thư mục gốc dự án)"],
], [3, 6]));

const doc = new Document({
  creator: "KLTN", title: "Báo cáo tổng hợp thực nghiệm",
  styles: {
    default: { document: { run: { font: FONT, size: 21 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 36, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 0, after: 200 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 30, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 240, after: 160 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 25, bold: true, color: "2E5597" }, paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 22, bold: true, color: "404040" }, paragraph: { spacing: { before: 180, after: 80 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: { config: [
    { reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 500, hanging: 260 } } } },
      { level: 1, format: LevelFormat.BULLET, text: "–", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 1000, hanging: 260 } } } }] },
    { reference: "num", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 500, hanging: 300 } } } }] },
  ] },
  sections: [{
    properties: { page: { margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ text: "Báo cáo tổng hợp thực nghiệm – cập nhật 28/11/2026", size: 16, color: "888888", font: FONT })] })] }) },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: ["Trang ", PageNumber.CURRENT, " / ", PageNumber.TOTAL_PAGES], size: 16, color: "888888", font: FONT })] })] }) },
    children: C,
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(process.argv[2], b); console.log("written", process.argv[2]); });
