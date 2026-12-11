// Build 2 submission documents (11/12/2026):
//   docs/huong_dan_cai_dat_su_dung.docx   – install + user guide for the web demo
//   docs/mo_ta_cau_hinh_thu_vien.docx     – configuration, 3rd-party libraries/services, DB / accounts (none)
// Run from D:/KLTN_Code:  NODE_PATH=<dir with node_modules/docx> node coconut_detection/tools/report_docx/build_tai_lieu_nop.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, ShadingType,
  HeadingLevel, AlignmentType, TableLayoutType, LevelFormat, BorderStyle, Header, Footer, PageNumber,
} = require("docx");

const ROOT = "D:/KLTN_Code";
const FONT = "Arial";
const W = 9026; // A4 text width at 1" margins (DXA)
const DATE = "11/12/2026";

const t = (s, o = {}) => new TextRun({ text: s, font: FONT, ...o });
const code = (s) => new TextRun({ text: s, font: "Consolas", size: 20 });
// inline `code` spans inside a string
function runs(s, base = {}) {
  return s.split(/(`[^`]+`)/).filter(Boolean).map((p) =>
    p.startsWith("`") ? new TextRun({ text: p.slice(1, -1), font: "Consolas", size: 20, ...base }) : t(p, base));
}
const P = (s, o = {}) => new Paragraph({ children: runs(s), spacing: { after: 120 }, ...o });
const PB = (lead, s) => new Paragraph({ children: [t(lead, { bold: true }), ...runs(s)], spacing: { after: 120 } });
const H1 = (s) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [t(s)] });
const H2 = (s) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: runs(s, { size: 25, bold: true, color: "2F5496" }) });
const LI = (s, lvl = 0) => new Paragraph({ children: runs(s), numbering: { reference: "b", level: lvl }, spacing: { after: 60 } });
const NI = (s, ref) => new Paragraph({ children: runs(s), numbering: { reference: ref, level: 0 }, spacing: { after: 60 } });
const NOTE = (s) => new Paragraph({
  children: runs(s, { italics: true }), spacing: { after: 120 },
  border: { left: { style: BorderStyle.SINGLE, size: 12, color: "C0504D", space: 6 } }, indent: { left: 200 },
});
function CODE(lines) {
  return lines.map((l, i) => new Paragraph({
    children: [code(l)], shading: { type: ShadingType.CLEAR, fill: "F2F2F2", color: "auto" },
    spacing: { after: i === lines.length - 1 ? 160 : 0 }, indent: { left: 200 },
  }));
}
function T(headers, rows, widths) {
  const sum = widths.reduce((a, b) => a + b, 0);
  const ws = widths.map((w) => Math.round((w / sum) * W));
  ws[ws.length - 1] += W - ws.reduce((a, b) => a + b, 0);
  const brd = { style: BorderStyle.SINGLE, size: 4, color: "999999" };
  const borders = { top: brd, bottom: brd, left: brd, right: brd };
  const cell = (s, i, head) => new TableCell({
    width: { size: ws[i], type: WidthType.DXA }, borders,
    shading: head ? { type: ShadingType.CLEAR, fill: "D9E2F3", color: "auto" } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({ children: runs(String(s), head ? { bold: true, size: 20 } : { size: 20 }) })],
  });
  return new Table({
    width: { size: W, type: WidthType.DXA }, columnWidths: ws, layout: TableLayoutType.FIXED,
    rows: [
      new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, i, true)) }),
      ...rows.map((r) => new TableRow({ children: r.map((c, i) => cell(c, i, false)) })),
    ],
  });
}
const GAP = () => new Paragraph({ children: [], spacing: { after: 120 } });

function doc(title, subtitle, children) {
  return new Document({
    creator: "Nhóm GFA26AI27",
    title,
    styles: {
      default: { document: { run: { font: FONT, size: 22 } } },
      paragraphStyles: [
        { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 36, bold: true }, paragraph: { spacing: { before: 0, after: 120 }, alignment: AlignmentType.CENTER, keepNext: true } },
        { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 30, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 300, after: 120 }, keepNext: true, outlineLevel: 0 } },
        { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 25, bold: true, color: "2F5496" }, paragraph: { spacing: { before: 200, after: 100 }, keepNext: true, outlineLevel: 1 } },
      ],
    },
    numbering: {
      config: [
        { reference: "b", levels: [
          { level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } },
          { level: 1, format: LevelFormat.BULLET, text: "–", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 1080, hanging: 270 } } } },
        ] },
        ...["n1", "n2", "n3", "n4", "n5"].map((r) => ({ reference: r, levels: [
          { level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 360 } } } },
        ] })),
      ],
    },
    sections: [{
      properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
      headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [t(`KLTN GFA26AI27 – ${title} – cập nhật ${DATE}`, { size: 16, color: "808080" })] })] }) },
      footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 18 })] })] }) },
      children: [
        new Paragraph({ heading: HeadingLevel.TITLE, children: [t(title)] }),
        new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: [t(subtitle, { italics: true, color: "555555" })] }),
        ...children,
      ],
    }],
  });
}

const DET_RUN = "outputs/kaggle/p_yolo26n_v6_A/outputs/runs/20261127-105646_p_yolo26n_v6_A_s42";
const CLS_RUN = "outputs/kaggle/cls_p_yolo26n_v4_r1024_1st_noes_lr001/outputs/runs/20261128-145725_cls_p_yolo26n_v4_r1024_1st_noes_lr001_s0";

// ---------------------------------------------------------------- document 1
const guide = doc(
  "Hướng dẫn cài đặt và sử dụng hệ thống",
  "Phát hiện, đếm cây dừa từ ảnh/video UAV và phân loại ảnh lá dừa (YOLO26)",
  [
    H1("1. Tổng quan"),
    P("Hệ thống gồm hai phần:"),
    LI("**Ứng dụng web demo** (chạy cục bộ trên CPU): đếm cây dừa trên ảnh UAV, đếm cây theo video bằng theo dõi đối tượng (YOLO26n + BoT-SORT), phân loại ảnh lá dừa healthy/diseased (YOLO26n-cls) kèm bản đồ Grad-CAM.".replace(/\*\*/g, "")),
    LI("**Mã nguồn huấn luyện và đánh giá** (thư mục `coconut_detection/`): chuẩn bị dữ liệu, huấn luyện YOLO26n và các baseline (Faster R-CNN, DeepForest, ConvNeXt-Tiny, EfficientNetV2-S), đánh giá, đo tốc độ.".replace(/\*\*/g, "")),
    P("Tài liệu này hướng dẫn cài đặt và chạy ứng dụng web demo (mục 2–7). Huấn luyện lại mô hình được tóm tắt ở mục 8."),
    NOTE("Hệ thống không dùng cơ sở dữ liệu và không có tài khoản đăng nhập (chi tiết trong tài liệu “Mô tả cấu hình, thư viện và dịch vụ bên thứ 3”)."),

    H1("2. Yêu cầu hệ thống"),
    T(["Thành phần", "Yêu cầu", "Ghi chú"], [
      ["Hệ điều hành", "Windows 10/11 64-bit hoặc Linux 64-bit", "Đã chạy thử trên Windows 11"],
      ["Python", "3.11", "Đã kiểm với Python 3.11.1"],
      ["CPU", "CPU Intel x86-64 (OpenVINO)", "Máy thử: Intel Core i7-1260P"],
      ["RAM", "Khuyến nghị 16 GB", "Máy thử: 16 GB; xử lý video 4K tốn nhiều bộ nhớ"],
      ["GPU", "Không bắt buộc cho demo", "Demo chạy trên CPU (OpenVINO INT8)"],
      ["Trình duyệt", "Chrome, Edge hoặc Firefox bản mới", "Truy cập http://127.0.0.1:8000"],
      ["Docker (tùy chọn)", "Docker Desktop / Docker Engine", "Chỉ khi chạy bằng Docker (mục 5.2)"],
    ], [2, 3, 3]),

    H1("3. Cấu trúc thư mục bàn giao"),
    T(["Đường dẫn (trong `coconut_detection/`)", "Nội dung"], [
      ["`detection/`", "Phát hiện, đếm cây, tracking video, ứng dụng web (`detection/deployment/`), cấu hình (`detection/configs/`)"],
      ["`classification/`", "Phân loại ảnh lá (YOLO26n-cls, ConvNeXt-Tiny, EfficientNetV2-S)"],
      ["`shared/`", "Hàm dùng chung: đọc cấu hình, đường dẫn, huấn luyện"],
      ["`cloud/`", "Script đẩy việc huấn luyện lên Kaggle / AWS SageMaker (chỉ dùng khi train)"],
      ["`requirements*.txt`", "Danh sách thư viện (xem mục 4)"],
      ["`Dockerfile`, `.dockerignore`", "Đóng gói ứng dụng web demo"],
      [`${DET_RUN}/ultralytics/weights/`, "Trọng số detector YOLO26n (v6, seed 42): `last.pt` và `last_int8_openvino_model/`"],
      [`${CLS_RUN}/ultralytics/weights/`, "Trọng số classifier lá YOLO26n-cls 1024 px (seed 0): `last.pt` và `last_int8_openvino_model/`"],
    ], [5, 5]),
    P("Thư mục trọng số không nằm trong Git (dung lượng lớn). Khi cài trên máy mới, chép hai thư mục `weights/` ở trên vào đúng đường dẫn tương đối trong `coconut_detection/`. Chỉ cần `last.pt` và `last_int8_openvino_model/`; các file `epoch*.pt` không cần cho demo."),

    H1("4. Cài đặt môi trường Python"),
    NI("Giải nén mã nguồn, mở terminal tại thư mục `coconut_detection/`.", "n1"),
    NI("Tạo và kích hoạt môi trường ảo:", "n1"),
    ...CODE(["python -m venv .venv", ".venv\\Scripts\\activate          # Windows", "source .venv/bin/activate         # Linux"]),
    NI("Cài PyTorch bản CPU (đúng phiên bản đã dùng):", "n1"),
    ...CODE(["pip install --index-url https://download.pytorch.org/whl/cpu torch==2.4.1 torchvision==0.19.1"]),
    NI("Cài thư viện cho ứng dụng demo (Ultralytics, OpenVINO, FastAPI…):", "n1"),
    ...CODE(["pip install -r requirements-docker.txt"]),
    NI("(Chỉ khi cần huấn luyện/đánh giá lại) cài thêm đủ thư viện huấn luyện:", "n1"),
    ...CODE(["pip install -r requirements.txt -r requirements-deploy.txt openvino==2026.4.1"]),
    NI("Chép trọng số vào hai thư mục `weights/` ở mục 3.", "n1"),
    NI("Nếu thiếu thư mục `last_int8_openvino_model/`, tạo lại bằng (cần dữ liệu hiệu chỉnh `data/leaf_v4/sq1024_from_orig` cho classifier):", "n1"),
    ...CODE(["python detection/scripts/export_openvino.py --config detection/configs/deployment/video_v6_yolo.yaml"]),

    H1("5. Chạy ứng dụng web demo"),
    H2("5.1. Chạy trực tiếp bằng Python"),
    ...CODE(["python detection/scripts/web_demo.py"]),
    P("Khi terminal in `Mở http://127.0.0.1:8000`, mở địa chỉ này bằng trình duyệt. Lần đầu mất khoảng vài chục giây để nạp mô hình. Dừng bằng Ctrl+C."),
    P("Tham số dòng lệnh (đều có giá trị mặc định):"),
    T(["Tham số", "Mặc định", "Ý nghĩa"], [
      ["`--config`", "`detection/configs/deployment/video_v6_yolo.yaml`", "Cấu hình detector, tracker, classifier"],
      ["`--videos`", "`outputs/deploy/videos`", "Thư mục chứa video .mp4 hiển thị trong danh sách"],
      ["`--leaf_run`", "run classifier lá 1024 px seed 0", "Thư mục run chứa `ultralytics/weights/last.pt`"],
      ["`--leaf_imgsz`", "1024", "Kích thước ảnh đưa vào classifier lá"],
      ["`--host`", "127.0.0.1", "Địa chỉ lắng nghe (chỉ máy cục bộ)"],
      ["`--port`", "8000", "Cổng HTTP"],
    ], [2, 4, 4]),
    P("Ví dụ đổi cổng khi 8000 đã bị chiếm: `python detection/scripts/web_demo.py --port 8080`."),
    H2("5.2. Chạy bằng Docker (tùy chọn)"),
    P("Image chỉ chứa mã nguồn và cấu hình; trọng số (thư mục `outputs`) và video được gắn (mount) khi chạy. Các bước trên Windows (PowerShell), với mã nguồn đặt ở `D:\\KLTN_Code` (đổi đường dẫn nếu đặt nơi khác):"),
    NI("Bật Docker Desktop, đợi trạng thái “Engine running”.", "n5"),
    NI("Build image (chỉ cần làm lại khi sửa code):", "n5"),
    ...CODE([
      "cd D:\\KLTN_Code\\coconut_detection",
      "docker build -t coconut-demo .",
    ]),
    NI("Chép video demo (.mp4) vào `D:\\KLTN_Code\\coconut_detection\\outputs\\deploy\\videos\\` (hoặc tải lên trên giao diện sau).", "n5"),
    NI("Chạy container trong cùng cửa sổ, sau lệnh `cd` ở bước 2 (`${PWD}` là thư mục hiện tại nên lệnh chạy được dù mã nguồn đặt ở đâu):", "n5"),
    ...CODE([
      "docker run --rm --name coconut-demo -p 8000:8000 `",
      "  -v \"${PWD}\\outputs:/app/outputs\" `",
      "  -v \"${PWD}\\outputs\\deploy\\videos:/data/videos\" `",
      "  coconut-demo",
    ]),
    NI("Đợi khoảng 20–30 giây cho mô hình nạp xong, mở http://localhost:8000.", "n5"),
    NI("Dừng: Ctrl+C trong cửa sổ đang chạy, hoặc `docker stop coconut-demo` ở cửa sổ khác. Nếu cổng 8000 bận, đổi `-p 8080:8000` và mở http://localhost:8080.", "n5"),
    H2("5.3. Chạy trên máy khác bằng image đóng gói sẵn (khuyến nghị khi bàn giao)"),
    P("Image `coconut-demo-full` chứa sẵn mã nguồn, thư viện, 2 mô hình demo (YOLO26n detect s42 và YOLO26n-cls s0: `last.pt` + bản OpenVINO INT8) và 4 video demo từ Pexels. Máy đích chỉ cần Docker Desktop, không cần mã nguồn, Python hay Internet."),
    PB("Trên máy đã build (tạo file bàn giao, khoảng 2 GB): ", ""),
    ...CODE([
      "cd D:\\KLTN_Code\\coconut_detection",
      "docker build -t coconut-demo .",
      "docker build -f Dockerfile.demo --build-context demo=outputs/_staging/docker_demo_ctx -t coconut-demo-full .",
      "docker save coconut-demo-full -o coconut-demo-full.tar",
    ]),
    PB("Trên máy đích: ", "chép `coconut-demo-full.tar` sang, mở PowerShell tại thư mục chứa file rồi chạy:"),
    ...CODE([
      "docker load -i coconut-demo-full.tar",
      "docker run --rm --name coconut-demo -p 8000:8000 coconut-demo-full",
    ]),
    P("Mở http://localhost:8000; 4 video demo có sẵn trong danh sách. Video kết quả nằm trong container và mất khi dừng container (xem trực tiếp trên giao diện)."),
    NOTE("Đã chạy thử ngày 11/12/2026 không gắn thư mục nào: đếm ảnh UAV, phân loại ảnh lá và xử lý trọn video 19063469 (205/205 khung) đều chạy, không có lỗi."),
    P("Image mặc định chạy `web_demo.py --host 0.0.0.0 --port 8000 --config detection/configs/deployment/video_v6_yolo.yaml --videos /data/videos`."),
    NOTE("Đã chạy thử ngày 11/12/2026 cả hai cách (Python và Docker 28.1.1): /api/info, /api/videos, đếm ảnh UAV (/api/count) và phân loại ảnh lá (/api/leaf) đều trả kết quả, không có lỗi."),

    H1("6. Dữ liệu demo"),
    P("Hệ thống không có cơ sở dữ liệu nên không có script tạo bảng hay script sinh dữ liệu demo. Dữ liệu demo là các tệp ảnh/video đưa trực tiếp vào ứng dụng:"),
    T(["Loại", "Tệp / nguồn", "Cách dùng"], [
      ["Video UAV", "`test_demo.mp4`, `16341599_3840_2160_30fps.mp4`, `19063469-uhd_3840_2160_24fps.mp4`, `4618279-uhd_2560_1440_30fps.mp4` (thư mục gốc bàn giao). Nguồn: Pexels (pexels.com), dùng theo giấy phép Pexels", "Chép vào thư mục `--videos` (mặc định `outputs/deploy/videos/`) hoặc tải lên trong giao diện (lưu vào `<videos>/uploads/`)"],
      ["Ảnh UAV", "Ảnh test của dataset v6 (thai_lan, AAA)", "Kéo thả vào mục “Tải ảnh UAV”"],
      ["Ảnh lá dừa", "Ảnh test của tập lá data_v4", "Kéo thả vào mục “Tải ảnh lá” (chọn được nhiều ảnh)"],
    ], [2, 4, 4]),
    P("Video 4K được tự mã hóa lại một lần sang Full HD (H.264) để chạy nhanh hơn; bản tạm lưu ở `outputs/deploy/video_input_cache/`, video gốc không bị sửa."),

    H1("7. Hướng dẫn sử dụng giao diện"),
    H2("7.1. Đếm cây trên ảnh UAV"),
    NI("Chọn chế độ **Bay cao** (ảnh chụp xa, nhiều cây nhỏ) hoặc **Bay gần** (ảnh chụp gần).".replace(/\*\*/g, ""), "n2"),
    NI("Kéo thả hoặc chọn một ảnh vào ô “Tải ảnh UAV”.", "n2"),
    NI("Kết quả: số cây đếm được và các khung (bounding box) vẽ trên ảnh. Thanh trượt “Ngưỡng điểm hiển thị” chỉ thay đổi các khung được vẽ; số đếm chính thức dùng ngưỡng đã chọn trên tập validation (0.57 bay cao, 0.60 bay gần).", "n2"),
    NI("Tùy chọn phân loại tán cây: gán nhãn “Bình thường”/“Có dấu hiệu” cho từng tán. Classifier được huấn luyện trên ảnh lá chụp cận nên kết quả trên tán cây UAV chưa được kiểm chứng (giao diện có hiện cảnh báo).", "n2"),
    H2("7.2. Đếm cây theo video"),
    NI("Chọn video trong danh sách hoặc tải lên tệp .mp4.", "n3"),
    NI("Chọn chế độ: Bay cao (chỉ phát hiện + theo dõi) hoặc Bay gần (phát hiện + theo dõi + phân loại tán).", "n3"),
    NI("Tùy chọn: “mỗi n khung” (bỏ qua bớt khung) và “thời gian thực” (bỏ khung trễ để theo kịp tốc độ video).", "n3"),
    NI("Bấm chạy; video kết quả hiển thị trực tiếp kèm ID theo dõi và số cây cộng dồn. Các nút Tạm dừng / Tiếp tục / Dừng điều khiển quá trình xử lý. Video kết quả được lưu ở `outputs/deploy/video/`.", "n3"),
    P("Trong lúc video đang chạy, chức năng đếm ảnh cùng chế độ sẽ báo bận (lỗi 409) cho tới khi video xong."),
    H2("7.3. Phân loại ảnh lá dừa"),
    NI("Kéo thả một hoặc nhiều ảnh lá vào ô “Tải ảnh lá”.", "n4"),
    NI("Kết quả: nhãn healthy/diseased và xác suất (ngưỡng 0.5). “Grad-CAM cả lá” hiển thị vùng mô hình chú ý.", "n4"),
    NI("“Quét cửa sổ ở độ phân giải gốc”: cắt ảnh thành các cửa sổ (mặc định 1024 px, chồng 0.25) để soi các đốm nhỏ có thể mất khi thu nhỏ ảnh.", "n4"),
    NOTE("Nhãn healthy/diseased là nhãn của tập dữ liệu, không phải chẩn đoán nông học đã được kiểm chứng."),

    H1("8. Huấn luyện và đánh giá lại (tóm tắt)"),
    P("Các lệnh chính (chạy trong `coconut_detection/`, sau khi cài đủ thư viện ở bước 5 của mục 4); chi tiết trong `README.md`, `detection/README.md`, `classification/README.md`:"),
    ...CODE([
      "python detection/scripts/train.py --config detection/configs/models/p_yolo26n_v6_A.yaml --seeds 42 43 44",
      "python detection/scripts/score_protocol.py ...          # chấm theo giao thức v6",
      "python classification/scripts/train.py --config classification/configs/models/p_yolo26n_cls_v4_r1024_1st_noes.yaml --seeds 0 1 2",
      "python detection/scripts/analysis/tracking_eval_video.py ...   # đánh giá tracking với GT CVAT",
    ]),
    P("Dữ liệu huấn luyện (ảnh UAV, ảnh lá) không nằm trong mã nguồn; đường dẫn dữ liệu cấu hình trong `shared/configs/paths.yaml` và `detection/configs/data/`. Huấn luyện trên GPU (đã dùng Kaggle T4 và AWS SageMaker), không khuyến nghị huấn luyện trên CPU."),

    H1("9. Lỗi thường gặp"),
    T(["Hiện tượng", "Nguyên nhân", "Cách xử lý"], [
      ["`... _openvino_model missing: run python detection/scripts/export_openvino.py first`", "Thiếu thư mục mô hình OpenVINO INT8", "Chép thư mục `last_int8_openvino_model/` hoặc chạy lệnh export ở mục 4 bước 7"],
      ["`Không thấy trọng số lá: ...last.pt`", "Thiếu `last.pt` của classifier lá", "Chép trọng số vào đúng thư mục run (mục 3)"],
      ["Lỗi 409 “Bộ phát hiện đang chạy video”", "Đang xử lý video cùng chế độ", "Đợi video xong hoặc bấm Dừng"],
      ["Không mở được cổng 8000", "Cổng đang bị chương trình khác dùng", "Chạy với `--port 8080`"],
      ["Video chạy giật, bỏ nhiều khung", "CPU yếu / video độ phân giải cao", "Bật “mỗi n khung” > 1 hoặc dùng video Full HD"],
    ], [4, 3, 3]),

    H1("Phụ lục. Danh sách checkpoint cuối của các mô hình đã huấn luyện"),
    P("Đường dẫn tính từ `coconut_detection/outputs/`. Mỗi mô hình 3 seed; bản dùng cho demo được đánh dấu (demo). Checkpoint lấy theo quy tắc đã chốt trước khi đọc test: YOLO26 dùng `last.pt` (epoch cuối); baseline detection bảng chính dùng `last.ckpt` (epoch 40, tiền xử lý giống YOLO); bản công thức gốc ở mục B dùng `best.ckpt` (dừng sớm); baseline classification dùng `final.pt` (epoch 50)."),
    H2("A. Detection – bảng kết quả chính (split v6; baseline dùng tiền xử lý YOLO, chốt 11/12)"),
    T(["Mô hình", "Seed", "Thư mục run", "Checkpoint"], [
      ["YOLO26n (cấu hình A, 40 epoch)", "42 (demo)", "`kaggle/p_yolo26n_v6_A/outputs/runs/20261127-105646_p_yolo26n_v6_A_s42`", "`ultralytics/weights/last.pt` + `last_int8_openvino_model/`"],
      ["", "43", "`kaggle/p_yolo26n_v6_A/outputs/runs/20261127-155342_p_yolo26n_v6_A_s43`", "`ultralytics/weights/last.pt`"],
      ["", "44", "`kaggle/p_yolo26n_v6_A/outputs/runs/20261127-161255_p_yolo26n_v6_A_s44`", "`ultralytics/weights/last.pt`"],
      ["Faster R-CNN R50-FPN (tiền xử lý YOLO, 40 epoch)", "42 / 43 / 44", "`aws/coconut-d1-frcnn-r50fpn-v6-yoloprep-e40-*/runs/{20261209-045726, 20261209-040058, 20261209-035759}_d1_frcnn_r50fpn_v6_yoloprep_e40_s{42,43,44}`", "`checkpoints/last.ckpt`"],
      ["DeepForest fine-tune (tiền xử lý YOLO, 40 epoch)", "42", "`kaggle/d2_deepforest_finetune_v6_yoloprep_e40/outputs/runs/20261208-154307_d2_deepforest_finetune_v6_yoloprep_e40_s42`", "`checkpoints/last.ckpt`"],
      ["", "43 / 44", "`aws/coconut-d2-deepforest-finetune-v6-yoloprep-e40-*/runs/{20261209-035810, 20261209-045740}_d2_deepforest_finetune_v6_yoloprep_e40_s{43,44}`", "`checkpoints/last.ckpt`"],
    ], [3, 1.3, 6, 3]),
    H2("B. Detection – để đối chiếu (mục A7.1 và A10 báo cáo chi tiết)"),
    T(["Mô hình", "Seed", "Thư mục run", "Checkpoint"], [
      ["Faster R-CNN công thức gốc (dừng sớm)", "42", "`kaggle/d1_frcnn_r50fpn_v6/outputs/runs/20261127-155355_d1_frcnn_r50fpn_v6_s42`", "`checkpoints/best.ckpt`"],
      ["", "43", "`kaggle/d1_frcnn_r50fpn_v6/outputs/runs/20261127-161504_d1_frcnn_r50fpn_v6_s43`", "`checkpoints/best.ckpt`"],
      ["", "44", "`kaggle/d1_frcnn_r50fpn_v6/outputs/runs/20261127-161851_d1_frcnn_r50fpn_v6_s44`", "`checkpoints/best.ckpt`"],
      ["DeepForest công thức gốc (dừng sớm)", "42", "`kaggle/d2_deepforest_finetune_v6/outputs/runs/20261127-155520_d2_deepforest_finetune_v6_s42`", "`checkpoints/best.ckpt`"],
      ["", "43", "`kaggle/d2_deepforest_finetune_v6/outputs/runs/20261127-161758_d2_deepforest_finetune_v6_s43`", "`checkpoints/best.ckpt`"],
      ["", "44", "`kaggle/d2_deepforest_finetune_v6/outputs/runs/20261127-161358_d2_deepforest_finetune_v6_s44`", "`checkpoints/best.ckpt`"],
      ["Faster R-CNN e40", "42 / 43 / 44", "`kaggle/d1_frcnn_r50fpn_v6_e40/outputs/runs/{20261208-154402, 20261208-224815, 20261208-233359}_d1_frcnn_r50fpn_v6_e40_s{42,43,44}`", "`checkpoints/last.ckpt`"],
      ["DeepForest e40", "42 / 43 / 44", "`kaggle/d2_deepforest_finetune_v6_e40/outputs/runs/{20261208-154503, 20261209-025149, 20261209-054945}_d2_deepforest_finetune_v6_e40_s{42,43,44}`", "`checkpoints/last.ckpt`"],
    ], [3, 1.3, 6, 3]),
    P("Các run trùng seed (FRCNN `…181726_s43`, `…203650_s44`; DeepForest `…190014_s43`; YOLO `…183405_s44`) chỉ dùng để kiểm tra tái lập, không dùng trong bảng kết quả."),
    H2("C. Classification – ảnh lá data_v4, 1024 px, 50 epoch"),
    T(["Mô hình", "Seed", "Thư mục run", "Checkpoint"], [
      ["YOLO26n-cls", "0 (demo)", "`kaggle/cls_p_yolo26n_v4_r1024_1st_noes_lr001/outputs/runs/20261128-145725_cls_p_yolo26n_v4_r1024_1st_noes_lr001_s0`", "`ultralytics/weights/last.pt` + `last_int8_openvino_model/`"],
      ["", "1", "`kaggle/cls_p_yolo26n_v4_r1024_1st_noes_lr001/outputs/runs/20261128-213922_cls_p_yolo26n_v4_r1024_1st_noes_lr001_s1`", "`ultralytics/weights/last.pt`"],
      ["", "2", "`kaggle/cls_p_yolo26n_v4_r1024_1st_noes_lr001/outputs/runs/20261128-191855_cls_p_yolo26n_v4_r1024_1st_noes_lr001_s2`", "`ultralytics/weights/last.pt`"],
      ["ConvNeXt-Tiny", "0 / 1 / 2", "`kaggle/cls_b_convnext_tiny_v4_r1024_e50/outputs/runs/{20261129-073355, 20261129-082556, 20261129-082950}_cls_b_convnext_tiny_v4_r1024_e50_s{0,1,2}`", "`final.pt`"],
      ["EfficientNetV2-S", "0 / 1 / 2", "`kaggle/cls_b_efficientnetv2s_v4_r1024_e50/outputs/runs/{20261129-073416, 20261129-082653, 20261129-073625}_cls_b_efficientnetv2s_v4_r1024_e50_s{0,1,2}`", "`final.pt`"],
    ], [3, 1.3, 6, 3]),
  ],
);

// ---------------------------------------------------------------- document 2
const LIBS = [
  ["PyTorch (torch)", "2.4.1", "BSD-3-Clause", "Nền tảng deep learning (huấn luyện, suy luận)"],
  ["torchvision", "0.19.1", "BSD-3-Clause", "Faster R-CNN R50-FPN, ConvNeXt-Tiny, EfficientNetV2-S, xử lý ảnh"],
  ["Ultralytics", "8.4.190", "AGPL-3.0", "YOLO26n (detection), YOLO26n-cls (classification), tracker BoT-SORT/ByteTrack"],
  ["DeepForest", "2.1.0", "MIT", "Baseline RetinaNet phát hiện tán cây (checkpoint `weecology/deepforest-tree`)"],
  ["transformers", "4.55.4", "Apache-2.0", "Phụ thuộc của DeepForest 2.x"],
  ["PyTorch Lightning", "2.6.6", "Apache-2.0", "Vòng huấn luyện cho baseline"],
  ["torchmetrics", "1.9.0", "Apache-2.0", "Tính mAP khi validation"],
  ["OpenVINO", "2026.4.1", "Apache-2.0", "Suy luận CPU, lượng tử hóa INT8"],
  ["SAHI", "0.12.8", "MIT", "Suy luận theo tile (ảnh UAV lớn)"],
  ["ensemble-boxes", "1.0.9", "MIT", "Gộp box (WBF/NMS) giữa các tile"],
  ["pycocotools", "2.0.11", "BSD", "Chỉ số mAP chuẩn COCO"],
  ["scikit-learn", "1.9.1", "BSD-3-Clause", "Chỉ số phân loại, chia nhóm dữ liệu"],
  ["albumentations", "2.0.8", "MIT", "Tăng cường dữ liệu"],
  ["OpenCV (opencv-python)", "theo Ultralytics", "Apache-2.0", "Đọc/ghi ảnh-video, CLAHE, SIFT homography"],
  ["NumPy", "2.3.3", "BSD-3-Clause", "Tính toán mảng"],
  ["Pillow", "11.3.0", "MIT-CMU (HPND)", "Đọc ảnh"],
  ["PyYAML", "6.0.3", "MIT", "Đọc file cấu hình YAML"],
  ["matplotlib", "theo môi trường", "PSF/matplotlib license", "Vẽ biểu đồ kết quả"],
  ["FastAPI", "0.120.4", "MIT", "Web API của ứng dụng demo"],
  ["Uvicorn", "0.38.0", "BSD-3-Clause", "Máy chủ ASGI chạy FastAPI"],
  ["python-multipart", "0.0.20", "Apache-2.0", "Nhận tệp tải lên (ảnh, video)"],
  ["kaggle", "2.2.5", "Apache-2.0", "Đẩy/kéo notebook huấn luyện trên Kaggle"],
  ["boto3", "≥ 1.34", "Apache-2.0", "Gọi AWS S3 / SageMaker"],
  ["Optuna", "5.0.0", "MIT", "Chỉ dùng ở các thí nghiệm cũ (v4/v5); không dùng cho kết quả cuối"],
];

const config = doc(
  "Mô tả cấu hình, thư viện và dịch vụ bên thứ 3",
  "Hệ thống phát hiện, đếm cây dừa từ ảnh UAV và phân loại ảnh lá dừa (YOLO26)",
  [
    H1("1. Cơ sở dữ liệu"),
    PB("Không áp dụng. ", "Hệ thống không dùng cơ sở dữ liệu: ứng dụng nhận ảnh/video, chạy mô hình và trả kết quả trực tiếp (JSON, ảnh/video có vẽ khung). Vì vậy không có script tạo bảng, không có script sinh dữ liệu mẫu và không có connection string."),
    P("Dữ liệu được lưu dưới dạng tệp:"),
    T(["Dữ liệu", "Vị trí", "Định dạng"], [
      ["Nhãn UAV", "Thư mục dataset (cấu hình trong `detection/configs/data/split_v6.yaml`)", "YOLO txt, lớp 0 `coconut_tree`"],
      ["Ảnh lá", "Thư mục `data_v4/{train,val,test}/{healthy,diseased}`", "Ảnh JPG theo thư mục lớp"],
      ["GT tracking", "`outputs/analysis/tracking_video/cvat_kit/19063469_cvat_export/gt/gt.txt`", "MOTChallenge (xuất từ CVAT)"],
      ["Video tải lên", "`<thư mục videos>/uploads/`", "MP4"],
      ["Kết quả demo", "`outputs/deploy/video/`, `outputs/deploy/video_input_cache/`", "MP4, CSV"],
      ["Kết quả thí nghiệm", "`outputs/` (runs, final_protocol_v6, analysis, tong_hop_chi_so)", "CSV, JSON, XLSX, PNG"],
    ], [2, 5, 3]),

    H1("2. Cấu hình ứng dụng web demo"),
    H2("2.1. Địa chỉ và cổng (API Port)"),
    T(["Cách chạy", "Host", "Port", "URL"], [
      ["`python detection/scripts/web_demo.py`", "127.0.0.1", "8000", "http://127.0.0.1:8000"],
      ["Docker (`Dockerfile`)", "0.0.0.0 (trong container)", "8000 (EXPOSE 8000)", "http://localhost:8000 với `-p 8000:8000`"],
    ], [4, 3, 2, 3]),
    P("Đổi bằng tham số `--host` và `--port`. Mặc định chỉ nghe trên máy cục bộ (127.0.0.1)."),
    H2("2.2. Các file cấu hình"),
    T(["File", "Vai trò"], [
      ["`detection/configs/deployment/video_pipeline.yaml`", "Cấu hình gốc: tracker, keyframe, số luồng, cache video, chế độ bay cao/bay gần"],
      ["`detection/configs/deployment/video_v6_yolo.yaml`", "Cấu hình dùng cho demo (kế thừa file trên): mô hình v6, ngưỡng, classifier 1024 px"],
      ["`detection/configs/deployment/video_v6_{frcnn,df}.yaml`", "Biến thể demo với baseline Faster R-CNN / DeepForest"],
      ["`detection/configs/deployment/video_v6_yolo_trackeval_{botsort,bytetrack}.yaml`", "Cấu hình đánh giá tracking (không phân loại)"],
      ["`detection/configs/evaluation/protocol_v6.yaml`", "Giao thức chấm detection/đếm (chọn ngưỡng trên val)"],
      ["`shared/configs/paths.yaml`", "Đường dẫn dữ liệu"],
    ], [5, 5]),
    H2("2.3. Tham số chính của `video_v6_yolo.yaml`"),
    T(["Khóa", "Giá trị", "Ý nghĩa"], [
      ["`device`", "cpu", "Thiết bị suy luận"],
      ["`backend`", "openvino_int8", "Detector chạy OpenVINO INT8"],
      ["`detector.run`", `\`${DET_RUN}\``, "Run YOLO26n v6 cấu hình A, seed 42 (dùng `last.pt`)"],
      ["`detector.postprocess.far`", "core_nms, IoU 0.3, score_thr 0.57", "Hậu xử lý chế độ bay cao (chọn trên val)"],
      ["`detector.postprocess.near`", "core_nms, IoU 0.3, score_thr 0.60", "Hậu xử lý chế độ bay gần (chọn trên val)"],
      ["`classifier.run`", `\`${CLS_RUN}\``, "YOLO26n-cls 1024 px, seed 0, `last.pt` (epoch 50)"],
      ["`classifier.backend`, `imgsz`", "openvino_int8, 1024", "Classifier chạy INT8, ảnh vào 1024 px"],
      ["`classifier.threshold`", "healthy, 0.5", "Ngưỡng lớp healthy"],
      ["`classifier.display`", "Bình thường / Có dấu hiệu", "Nhãn hiển thị trên giao diện"],
      ["`tracker`", "BoT-SORT; track_buffer 30, match_thresh 0.8, gmc sparseOptFlow, min_track_frames 2", "Theo dõi cây giữa các khung"],
      ["`keyframes`", "max_shift 0.5, max_interval 24", "Chỉ phát hiện ở keyframe theo độ dịch chuyển ảnh"],
      ["`openvino_threads`", "detector 4, classifier 2", "Số luồng CPU"],
      ["`input_max_side`", "1920", "Video lớn hơn được mã hóa lại sang Full HD một lần"],
      ["`out_dir`, `input_cache_dir`", "`outputs/deploy/video`, `outputs/deploy/video_input_cache`", "Nơi lưu video kết quả và video tạm"],
    ], [3, 4, 3]),
    H2("2.4. Danh sách API (FastAPI)"),
    T(["Phương thức", "Đường dẫn", "Chức năng"], [
      ["GET", "`/`", "Giao diện web"],
      ["GET", "`/api/info`", "Thông tin mô hình, backend, các chế độ"],
      ["POST", "`/api/count`", "Đếm cây trên một ảnh (form: file, profile far/near, classify)"],
      ["POST", "`/api/leaf`", "Phân loại ảnh lá, Grad-CAM, quét cửa sổ (form: file, cam, scan, win, overlap)"],
      ["GET", "`/api/videos`", "Danh sách video có sẵn"],
      ["POST", "`/api/video/upload`", "Tải lên video .mp4"],
      ["POST", "`/api/video/start` · `pause` · `resume` · `stop`", "Điều khiển xử lý video"],
      ["GET", "`/api/video/status`", "Trạng thái và số cây hiện tại"],
      ["GET", "`/api/video/stream`", "Luồng khung hình kết quả (MJPEG)"],
      ["GET", "`/api/video/file/{name}`", "Tải video kết quả"],
    ], [2, 4, 5]),
    H2("2.5. Token và biến môi trường"),
    P("Ứng dụng demo không cần token, khóa API hay biến môi trường bí mật. File `.env` ở thư mục gốc dự án chỉ khai báo `PYTHONPATH` cho VS Code (không chứa bí mật) và không được đưa vào image Docker."),

    H1("3. Dịch vụ bên thứ 3 (3rd party)"),
    P("Ứng dụng demo chạy hoàn toàn cục bộ, không gọi dịch vụ ngoài. Các dịch vụ dưới đây chỉ dùng trong giai đoạn huấn luyện/gán nhãn:"),
    T(["Dịch vụ", "Mục đích", "Cấu hình / nơi đặt thông tin xác thực"], [
      ["Kaggle (Notebooks, Datasets)", "Huấn luyện trên GPU T4; lưu dataset riêng tư", "Đăng nhập `kaggle auth login` hoặc file `~/.kaggle/kaggle.json`; script `cloud/scripts/kaggle_kernel.py`, `kaggle_push.py`"],
      ["AWS SageMaker + S3", "Huấn luyện baseline trên GPU (L40S, A10G); lưu dữ liệu", "AWS CLI profile (`~/.aws/credentials`); region, role, bucket trong `cloud/configs/sagemaker.yaml`; script `cloud/scripts/sagemaker_job.py`, `s3_push.py`"],
      ["CVAT (app.cvat.ai)", "Gán/sửa ID cây trong video để làm GT tracking", "Tài khoản CVAT của nhóm; dữ liệu xuất về dạng MOTChallenge"],
      ["GitHub releases của Ultralytics / PyTorch Hub", "Tải trọng số pretrained (yolo26n.pt, yolo26n-cls.pt, COCO/ImageNet)", "Không cần token; tải tự động lần đầu"],
      ["Pexels (pexels.com)", "Nguồn toàn bộ video demo", "Không cần tài khoản; dùng theo giấy phép Pexels"],
    ], [3, 3, 4]),
    NOTE("Thông tin xác thực (token, khóa, mật khẩu) không được ghi vào mã nguồn hay tài liệu này; mỗi người dùng tự đăng nhập bằng tài khoản của mình."),

    H1("4. Thư viện và framework bên thứ 3"),
    P("Phiên bản theo `requirements*.txt` và môi trường đã chạy (Python 3.11). License lấy từ metadata của gói đã cài."),
    T(["Thư viện", "Phiên bản", "License", "Dùng để"], LIBS, [3, 2, 2, 5]),
    GAP(),
    PB("Lưu ý license: ", "Ultralytics phát hành theo AGPL-3.0. Nếu phân phối phần mềm hoặc cung cấp nó như một dịch vụ qua mạng, phải công khai mã nguồn theo AGPL-3.0 hoặc mua license thương mại (Ultralytics Enterprise). Trong phạm vi khóa luận (nghiên cứu, demo cục bộ) không phát sinh yêu cầu này."),
    P("Các file danh sách thư viện:"),
    T(["File", "Dùng khi"], [
      ["`requirements.txt`", "Huấn luyện, đánh giá cục bộ"],
      ["`requirements-deploy.txt`", "Web API (FastAPI, Uvicorn, python-multipart)"],
      ["`requirements-docker.txt`", "Ứng dụng demo / image Docker (phiên bản cố định, kèm OpenVINO)"],
      ["`requirements-kaggle.txt`, `requirements-sagemaker.txt`, `requirements-cloud.txt`", "Môi trường huấn luyện trên Kaggle / SageMaker và script đẩy việc"],
    ], [5, 5]),
    P("Mô hình pretrained bên thứ 3: YOLO26n / YOLO26n-cls (Ultralytics), Faster R-CNN R50-FPN COCO (torchvision), DeepForest `weecology/deepforest-tree` (MIT), ConvNeXt-Tiny và EfficientNetV2-S ImageNet (torchvision)."),

    H1("5. Vai trò và tài khoản đăng nhập hệ thống demo"),
    PB("Không áp dụng. ", "Ứng dụng demo không có chức năng đăng nhập, không phân quyền (roles) và không có username/password. Mọi người mở được địa chỉ của ứng dụng đều dùng được toàn bộ chức năng."),
    P("Vì không có xác thực, ứng dụng mặc định chỉ nghe trên 127.0.0.1 (máy cục bộ). Không nên mở cổng 8000 ra Internet; nếu cần chia sẻ trong mạng nội bộ, chạy với `--host 0.0.0.0` trong mạng tin cậy."),
  ],
);

(async () => {
  const out = [
    [guide, "docs/huong_dan_cai_dat_su_dung.docx"],
    [config, "docs/mo_ta_cau_hinh_thu_vien.docx"],
  ];
  for (const [d, rel] of out) {
    const p = path.join(ROOT, rel);
    if (fs.existsSync(p)) throw new Error(`${p} đã tồn tại – không ghi đè`);
    fs.writeFileSync(p, await Packer.toBuffer(d));
    console.log("wrote", p);
  }
})();
