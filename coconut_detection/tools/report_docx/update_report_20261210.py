"""Add A14 (tracking scored against human-verified identities, video 19063469) to docs/bao_cao_chi_tiet_detection.docx.

Edits the current file in place (backup: *_20261209.docx), reusing the helpers and formatting of update_report_20261209.py.
Numbers: outputs/analysis/tracking_video/cvat_scores_19063469.csv (tracking_eval_video.py), fps_cpu.csv,
recall breakdown from the per-box comparison of tracks.csv with the CVAT ground truth (10/12).
Run from D:/KLTN_Code:  python coconut_detection/tools/report_docx/update_report_20261210.py
"""
import importlib.util
import shutil
import zipfile
from pathlib import Path

import pandas as pd

_s = importlib.util.spec_from_file_location("u9", Path(__file__).with_name("update_report_20261209.py"))
u = importlib.util.module_from_spec(_s)
_s.loader.exec_module(u)
H, P, LI, SRC, T, f = u.H, u.P, u.LI, u.SRC, u.T, u.f

ROOT = u.ROOT
TV = ROOT / "coconut_detection/outputs/analysis/tracking_video"


def a14():
    sc = pd.read_csv(TV / "cvat_scores_19063469.csv").set_index("tracker")
    fps = pd.read_csv(TV / "fps_cpu.csv", encoding="utf-8-sig")
    fps = fps[fps.video.str.startswith("19063469")].set_index("tracker")
    out = [H(2, "A14. Đánh giá tracking với ID do người xác nhận (video 19063469, 10/12)")]
    out.append(P("Mục này thay cho phần 'Độ đúng: chưa đo' của A12. Số HOTA/IDF1 bằng 'GT giả' (nối ID tự động trên ảnh nhãn, 09/12) chỉ là chẩn đoán, không dùng trong khóa luận."))

    out.append(H(3, "A14.1. Dữ liệu: video cắt ra và ID kiểm thủ công"))
    out.append(T(["Mục", "Giá trị"], [
        ["Video", "19063469 (bay vừa, bãi biển). Nguồn 4K 24 fps, cắt và mã hóa lại 1 lần sang Full HD 1920 × 1080 – đúng bản app đọc: 205 khung, 23,976 fps, 8,6 s"],
        ["Bước 1 – bản nháp", "Detector của app (YOLO26n A s42, OpenVINO INT8) chạy MỌI khung, ngưỡng 0,3 (thấp hơn app 0,57 để ít sót). ID nối giữa các khung bằng SIFT homography + Hungarian (IoU ≥ 0,3 sau khi chiếu box, cho phép mất tối đa 10 khung). Không dùng BoT-SORT hay ByteTrack để nháp → đáp án không nghiêng về tracker nào"],
        ["Bước 2 – kiểm thủ công", "Người gán mở trong CVAT, kiểm và sửa TOÀN BỘ 205 khung: gộp ID bị tách, tách ID nhảy sang cây khác, xóa box thừa, thêm/kéo dài box cây bị sót, chỉnh box lệch. Quy tắc: 1 cây dừa = 1 ID từ lúc vào tới lúc ra khỏi khung; box ôm tán; cây bị mép khung cắt vẫn gán nếu còn nhận ra là tán dừa"],
        ["Kết quả GT", "23 cây (23 ID), 1993 box (bản nháp 1741 → người gán thêm/kéo dài 252 box), 204 khung có box (khung 1 không có box), 58 % box chạm mép khung (cây đang vào/ra)"],
        ["Định dạng", "MOT 1.1: frame, id, x, y, w, h (pixel của bản Full HD)"]], [22, 78]))

    out.append(H(3, "A14.2. Cách app chạy khi đo: detector theo keyframe"))
    out.append(LI("Mỗi khung: tính chuyển động camera bằng GMC sparse optical flow (ảnh thu nhỏ 4 lần trên Full HD, tương đương 8 lần trên 4K) → ma trận affine A_t (2 × 3) từ khung t−1 sang t, cộng dồn A_acc = A_t · A_acc (dạng 3 × 3).", "GMC: "))
    out.append(LI("Khung t là keyframe nếu (số khung từ keyframe trước ≥ 24) hoặc (độ dịch trung bình của tâm box do A_acc ≥ 0,5 × cạnh tán trung vị). Ở video này mọi keyframe đều do giới hạn 24 khung: khung 2, 26, 50, …, 194 và 205 → 10/205 khung (4,9 %).", "Chọn keyframe: "))
    out.append(LI("Chỉ ở keyframe: chạy detector (tile như lúc train, gộp core_nms IoU 0,3, giữ box điểm ≥ 0,57) rồi gọi tracker.update một lần. Vì vậy với tracker, 1 bước thời gian = 1 khoảng keyframe (~24 khung, ~1 s), và track_buffer = 30 tính theo số lần cập nhật (30 keyframe), không theo khung video.", "Keyframe: "))
    out.append(LI("Không chạy detector, không cập nhật tracker. Box hiển thị = box tracker của keyframe gần nhất, dịch theo A_acc: mỗi góc (x, y) → A_acc · (x, y, 1)ᵀ, lấy hộp bao. Đây là box được chấm ở mọi khung.", "Khung giữa 2 keyframe: "))
    out.append(LI("Track được đếm nếu xuất hiện ở ≥ 2 keyframe; track chỉ thấy ở 1 keyframe vẫn được đếm nếu cạnh box ≥ 0,5 × cạnh trung vị và điểm ≥ 0,7 (edge_single). Số cây app = số track thỏa điều kiện.", "Đếm cây: "))
    out.append(LI("Tốc độ cao vì detector (~97 ms mỗi lần, có tile) chỉ chạy 10/205 khung; GMC ~11 ms chạy mọi khung. Nếu detect mọi khung thì < 10 FPS. Độ trễ này là cái giá của tốc độ và ảnh hưởng trực tiếp tới recall theo khung (A14.6).", "Hệ quả: "))

    out.append(H(3, "A14.3. Thuật toán 1 – ByteTrack (Zhang et al., ECCV 2022)"))
    out.append(P("Ý tưởng: ghép cả box điểm thấp (thường là vật bị che, mờ) vào track đã có thay vì bỏ đi; chỉ dùng vị trí (IoU), không dùng ngoại hình. Cài đặt: Ultralytics 8.4.190, BYTETracker."))
    out.append(LI("D_cao = {d : s_d ≥ τ_cao}, D_thấp = {d : τ_thấp < s_d < τ_cao}; τ_cao = 0,57 (= ngưỡng detector, cũng là ngưỡng tạo track mới), τ_thấp = 0,1.", "(1) Chia box theo điểm s: "))
    out.append(LI("trạng thái x = (cx, cy, a, h, ċx, ċy, ȧ, ḣ) với a = w/h. Dự đoán vận tốc hằng: x̂ = F·x, P̂ = F·P·Fᵀ + Q, F = [[I₄, I₄], [0, I₄]].", "(2) Bộ lọc Kalman: "))
    out.append(LI("chi phí c_ij = 1 − IoU(T̂_i, d_j) · s_j (fuse_score: nhân IoU với điểm box). Ghép Hungarian, chấp nhận cặp có c_ij ≤ 0,8 (match_thresh).", "(3) Ghép lần 1 – track với D_cao: "))
    out.append(LI("c_ij = 1 − IoU, chấp nhận c_ij ≤ 0,5 (IoU ≥ 0,5). Track vẫn không ghép được → trạng thái 'mất'.", "(4) Ghép lần 2 – track còn lại với D_thấp: "))
    out.append(LI("K = P̂·Hᵀ·(H·P̂·Hᵀ + R)⁻¹; x = x̂ + K·(z − H·x̂); P = (I − K·H)·P̂, với z là box được ghép.", "(5) Cập nhật Kalman cho cặp đã ghép: "))
    out.append(LI("box D_cao còn thừa có s ≥ 0,57 tạo track mới ở trạng thái CHƯA XÁC NHẬN (trừ lần cập nhật đầu tiên, được kích hoạt ngay). Track chưa xác nhận chỉ được xuất ra khi ghép được ở lần cập nhật sau (c ≤ 0,7); không ghép được thì bị xóa. Track 'mất' quá 30 lần cập nhật thì xóa.", "(6) Track mới và xóa track: "))
    out.append(LI("ByteTrack KHÔNG bù chuyển động camera: giữa 2 keyframe camera đã dịch ~24 khung nhưng Kalman chỉ dự đoán theo vận tốc cũ, nên IoU giữa vị trí dự đoán và box mới thường thấp → mất ghép, sinh ID mới.", "Hạn chế trong bài toán này: "))

    out.append(H(3, "A14.4. Thuật toán 2 – BoT-SORT (Aharon et al., arXiv:2206.14651, 2022) – dùng trong app"))
    out.append(P("BoT-SORT giữ nguyên các bước ghép (1)–(6) của ByteTrack và thêm 2 thay đổi (ReID tắt: with_reid = false, nên proximity_thresh/appearance_thresh không có tác dụng):"))
    out.append(LI("x = (cx, cy, w, h, ċx, ċy, ẇ, ḣ) – ước lượng trực tiếp rộng/cao thay vì tỷ lệ a, hợp với tán cây thay đổi hình dạng khi vào/ra mép khung.", "(a) Kalman theo rộng/cao: "))
    out.append(LI("trước khi ghép, trạng thái dự đoán của mọi track được biến đổi theo chuyển động camera A = [M | t] (M: 2 × 2 quay/co giãn, t: tịnh tiến): tâm p' = M·p + t; vận tốc v' = M·v; rộng/cao theo |M|; hiệp phương sai P' = M̃·P·M̃ᵀ (M̃ = khối chéo của M). Trong app, A = A_acc cộng dồn từ keyframe trước tới keyframe hiện tại (do pipeline tính, đưa vào tracker).", "(b) Bù chuyển động camera (CMC): "))
    out.append(LI("vị trí dự đoán của cây đã được dời đúng theo camera trước khi so IoU với box mới, nên ghép đúng dù camera dịch xa giữa 2 keyframe → ID ổn định.", "Tác dụng: "))

    out.append(H(3, "A14.5. Các chỉ số và công thức"))
    out.append(P("Mỗi khung, box GT và box tracker được ghép 1–1 bằng Hungarian trên IoU. CLEAR MOT, IDF1, precision/recall, MT/ML dùng ngưỡng IoU 0,5; HOTA lấy trung bình 19 ngưỡng α = 0,05; 0,10; …; 0,95 (định nghĩa TrackEval). Tự cài đặt trong detection/evaluation/tracking.py (motmetrics/TrackEval không cài được), đã kiểm bằng ví dụ tính tay."))
    out.append(T(["Chỉ số", "Công thức", "Ý nghĩa"], [
        ["TP, FP, FN", "TP: cặp GT–track ghép được (IoU ≥ 0,5); FP: box track thừa; FN: box GT không được ghép", "đơn vị là box trong từng khung"],
        ["IDSW", "số lần một cây GT được ghép với ID track khác ID ở lần ghép trước", "đổi ID"],
        ["MOTA", "1 − Σ(FN + FP + IDSW) / Σ GT", "gộp lỗi phát hiện và đổi ID; có thể âm"],
        ["Precision, Recall", "TP / (TP + FP); TP / (TP + FN)", "theo từng khung"],
        ["IDF1", "2·IDTP / (2·IDTP + IDFP + IDFN) = 2·IDTP / (Σ GT + Σ track)", "ghép 1–1 toàn video giữa ID GT và ID track sao cho số khung trùng (IDTP) lớn nhất; đo việc giữ đúng 1 ID suốt đời cây"],
        ["IDP, IDR", "IDTP / Σ track; IDTP / Σ GT", ""],
        ["DetA_α", "|TP_α| / (|TP_α| + |FN_α| + |FP_α|)", "chất lượng phát hiện ở ngưỡng α"],
        ["AssA_α", "(1/|TP_α|) · Σ_{c∈TP_α} |TPA(c)| / (|TPA(c)| + |FNA(c)| + |FPA(c)|)", "với mỗi cặp đúng c: TPA = số khung cùng cặp ID GT–track đó, FNA/FPA = số khung ID GT (ID track) đi với ID khác hoặc không ghép; chất lượng liên kết"],
        ["HOTA", "HOTA_α = √(DetA_α · AssA_α); HOTA = trung bình theo α", "cân bằng phát hiện và liên kết"],
        ["LocA", "trung bình IoU của các cặp TP (theo α)", "độ khít box"],
        ["MT / ML", "tỷ lệ cây GT được ghép ≥ 80 % / ≤ 20 % số khung của nó", ""],
        ["Sai số đếm", "N_app − N_GT; % = (N_app − N_GT) / N_GT", "N_app theo luật đếm A14.2"]], [14, 44, 42]))

    out.append(H(3, "A14.6. Kết quả đo"))
    rows = []
    for k, name in [("botsort", "BoT-SORT (app)"), ("bytetrack", "ByteTrack")]:
        r, q = sc.loc[k], fps.loc[k]
        rows.append([name, f(r.hota), f(r.deta), f(r.assa), f(r.loca), f(r.mota), f(r.idf1), int(r.idsw), f(r.precision), f(r.recall),
                     f(r.mt), f(r.ml), f"{int(r.count_app)} / {int(r.gt_trees)} ({f(r.count_err_pct, 1).replace('-', '−')} %)", f"{f(q.fps_mean, 1)} ± {f(q.fps_std, 1)}"])
    out.append(T(["Tracker", "HOTA", "DetA", "AssA", "LocA", "MOTA", "IDF1", "IDSW", "P", "R", "MT", "ML", "Đếm (app / GT)", "FPS CPU"],
                 rows, [13, 6, 6, 6, 6, 6, 6, 5, 6, 6, 5, 5, 12, 10]))
    out.append(LI("cả pipeline (đọc video Full HD, GMC mọi khung, detect có tile ở keyframe, tracking), CPU i7-1260P, trung bình ± độ lệch 3 lần đo, không ghi video, không tính bước mã hóa 4K → Full HD (1 lần mỗi video). Lần chạy có ghi video kết quả: 43,6 FPS.", "FPS: "))
    out.append(LI("BoT-SORT giữ ID tốt: IDSW 0, precision 0,967, IDP 0,967. ByteTrack đổi ID 6 lần và recall chỉ 0,339 do không bù chuyển động camera (A14.3). Tốc độ hai tracker như nhau vì phần tốn thời gian là detector và GMC, tracker chỉ chạy ở 10–11 keyframe.", "So sánh: "))
    out.append(LI("Cả hai đếm 20 / 23 cây (−13 %). Theo cây, BoT-SORT bắt được 20/23 cây (0,87).", "Đếm: "))

    out.append(H(3, "A14.7. Vì sao recall theo khung thấp (BoT-SORT, IoU 0,5)"))
    out.append(T(["Loại box GT", "Số box", "Tỷ lệ", "Ghi chú"], [
        ["Đúng (TP)", 1125, "56,4 %", ""],
        ["Cây đã hiện nhưng app chưa xuất box", 612, "30,7 %", "426 ở mép khung, 186 trong khung"],
        ["Đang theo thì mất", 164, "8,2 %", "162 ở mép (cây đang ra khỏi khung)"],
        ["Cây không bao giờ được theo (cây 6, 11, 23)", 68, "3,4 %", "đều ở mép; cây 23 vào ở 0,5 s cuối"],
        ["Box lệch (IoU 0,3–0,5)", 24, "1,2 %", ""]], [40, 12, 12, 36]))
    out.append(T(["Cây", "Xuất hiện (khung)", "Keyframe detect được", "App xuất lần đầu", "Trễ (khung)"], [
        ["1–4", 2, 2, 2, 0], [5, 37, 50, 74, 37], [7, 49, 74, 98, 49], [8, 61, 74, 98, 37], [9, 81, 98, 122, 41],
        [10, 96, 98, 122, 26], [12, 109, 122, 146, 37], [13, 111, 122, 146, 35], ["14, 15", 113, 122, 170, 57],
        [16, 115, 122, 146, 31], [17, 126, 146, 170, 44], [18, 139, 146, 170, 31], [19, 147, 170, 194, 47],
        [20, 161, 170, 194, 33], ["21, 22", "178, 179", 194, 205, "26–27"], ["6, 11, 23", "49, 101, 193", "—", "—", "không bao giờ"]], [14, 20, 22, 22, 22]))
    out.append(LI("cây mới chờ keyframe kế tiếp mới được detect (0–24 khung), rồi chờ thêm 1 keyframe vì track mới ở trạng thái chưa xác nhận, chỉ xuất ra khi ghép được lần 2 (A14.3 bước 6). Trễ mỗi cây mới 26–57 khung (1,1–2,4 s); cây có từ khung đầu: trễ 0.", "Nguyên nhân chính – độ trễ keyframe + xác nhận track: "))
    out.append(LI("cùng detector chạy mọi khung ở ngưỡng 0,3 trúng 87,3 % box GT; tại keyframe trúng 90/99. Recall theo khoảng cách tới keyframe gần nhất: 0,63 (0–5 khung) → 0,50 (≥ 18 khung).", "Detector không phải điểm nghẽn chính: "))
    out.append(LI("đếm chỉ cần mỗi cây được theo một lần, nên độ trễ không làm sai số đếm, trừ cây vào ở cuối clip (21–23). Recall/MOTA/DetA theo khung chủ yếu phạt độ trễ hiển thị → khóa luận báo cả mức khung (HOTA, MOTA, recall) và mức cây (số cây bắt được, sai số đếm).", "Ảnh hưởng tới đếm: "))

    out.append(H(3, "A14.8. Giới hạn và đề xuất"))
    out.append(LI("1 video 8,6 s, 23 cây, 1 cảnh (bãi biển, bay vừa). Khung 1 không có box GT; app cũng không xuất box ở khung này nên không ảnh hưởng số đo.", "Giới hạn: "))
    out.append(LI("Chạy lại app với keyframe tối đa 12 khung (thay 24) để đo đánh đổi độ trễ – tốc độ; làm thêm GT ID cho video 16341599 (9,9 s, bay cao) theo cùng quy trình. Chưa chạy.", "Đề xuất: "))
    out.append(SRC("Nguồn: outputs/analysis/tracking_video/cvat_scores_19063469.csv, fps_cpu.csv, cvat_kit/19063469_cvat_export/gt/gt.txt, botsort|bytetrack/19063469-uhd_3840_2160_24fps_far_det/; "
                   "script detection/scripts/analysis/prelabel_track_ids.py, tracking_eval_video.py (đã sửa lệch 1 khung: tracks.csv đánh số khung từ 1), detection/evaluation/tracking.py; "
                   "Ultralytics 8.4.190 trackers/byte_tracker.py, bot_sort.py; cấu hình detection/configs/deployment/video_v6_yolo_trackeval_{botsort,bytetrack}.yaml."))
    return "".join(out)


def det_fn(x):
    x = u.replace_text(x, "Cập nhật 09/12/2026 (thêm A10–A13).", "Cập nhật 10/12/2026 (thêm A10–A14).")
    s, e = u.para_bounds(x, "  A13. Demo video mượt hơn (08/12) và file tổng hợp chỉ số")
    x = x[:e] + u.toc_line("  A14. Đánh giá tracking với ID do người xác nhận (video 19063469, 10/12)") + x[e:]
    x = u.replace_text(x, "CHƯA ĐO: video chưa có ground truth → chưa có MOTA/IDF1/HOTA hay sai số đếm theo video; đã thấy track còn bị đứt",
                       "Đã đo trên 1 video có ID do người xác nhận: xem mục A14")
    x = u.replace_text(x, "Detector chỉ chạy khi camera dịch ≥ 0,5 cạnh khung hoặc sau tối đa 24 khung; khung khác chỉ dự đoán Kalman",
                       "Detector + tracker chỉ chạy ở keyframe: khi tâm box dịch ≥ 0,5 × cạnh tán trung vị hoặc sau tối đa 24 khung; khung khác hiển thị box của keyframe dịch theo chuyển động camera cộng dồn (không cập nhật tracker) – chi tiết A14.2")
    x = u.replace_text(x, "Tracking BoT-SORT chưa có GT video", "Tracking: GT ID thật 1 video, HOTA 0,496, IDSW 0 (A14)")
    x = u.insert_before_para(x, "PHẦN D. TỔNG HỢP TOÀN BỘ THỬ NGHIỆM VÀ CHỈ SỐ (25/10 → 09/12)", a14())
    return x


if __name__ == "__main__":
    path = ROOT / "docs/bao_cao_chi_tiet_detection.docx"
    bak = path.with_name(path.stem + "_20261209.docx")
    if not bak.exists():
        shutil.copy2(path, bak)
    zin = zipfile.ZipFile(bak)
    x = det_fn(zin.read("word/document.xml").decode("utf8"))
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for it in zin.infolist():
            zout.writestr(it, x.encode("utf8") if it.filename == "word/document.xml" else zin.read(it.filename))
    zin.close()
    tmp.replace(path)
    print("written", path)
