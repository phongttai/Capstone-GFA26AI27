const R = require("./det_runs.json");

const f = (x, d = 3) => (x === undefined || x === null ? "—" : Number(x).toFixed(d).replace(".", ","));
const fa = (x) => (x === undefined || x === null || x < 0 ? "—" : f(x));
const pct = (x) => (x === undefined || x === null ? "—" : f(x * 100, 1) + "%");
const POST = (c) => `${c.method === "core_nms" ? "core_nms" : c.method.toUpperCase()} IoU ${f(c.iou, 1)}, conf ${f(c.score_thr, 3)}${c.edge_margin ? `, lọc mép tile ${c.edge_margin} px` : ""}${c.frame_rule ? ", frame_rule" : ""}${c.score_thr_on_grid_edge ? " (**chạm biên lưới**)" : ""}`;

const BASE_V4 = "Công thức theo Fu et al. 2026; tile 512 chồng 25% cho YouTube, ảnh thai nguyên khung; tối đa 50 epoch, dừng sớm (patience 10).";
const META = [
  { k: "20261027-125509_d1_frcnn_r50fpn_v4_s42", name: "Faster R-CNN R50-FPN (baseline)", cfg: "d1_faster_rcnn_r50fpn.yaml", split: "v4", seed: 42, plat: "Kaggle, Tesla T4", ck: "best.ckpt (val mAP50)", note: "Lần train đầu tiên của dự án. " + BASE_V4 + " SGD lr 0,005, batch 4." },
  { k: "20261027-130327_d1_frcnn_r50fpn_v4_s42", name: "Faster R-CNN R50-FPN (baseline) – chạy lại", cfg: "d1_faster_rcnn_r50fpn.yaml", split: "v4", seed: 42, plat: "Kaggle", fail: "Kernel lỗi ở bước đánh giá: `FileNotFoundError` – không có `checkpoints/best.ckpt` (train.log). Không có số đo; bản dùng là #1." },
  { k: "20261027-163143_d2_deepforest_finetune_v4_s42", name: "DeepForest fine-tune (baseline)", cfg: "d2_deepforest_finetune.yaml", split: "v4", seed: 42, plat: "Kaggle", fail: "Kernel lỗi: `RuntimeError: Input type (torch.FloatTensor) and weight type (torch.cuda.FloatTensor)` (ảnh ở CPU, mô hình ở GPU). Không có số đo; seed 42 được train lại ở #5." },
  { k: "20261027-202712_p_yolo26n_clahe_v4_s42", name: "YOLO26n V1 (CLAHE, tile 640 cho far)", cfg: "p_yolo26n.yaml (tên run p_yolo26n_clahe_v4)", split: "v4", seed: 42, plat: "AWS SageMaker", ck: "best.pt giai đoạn 2", note: "2 giai đoạn (đóng băng backbone → mở toàn bộ lr × 0,1); SGD lr 0,01; mosaic 1,0; multi_scale ±25%; tham số từ Optuna." },
  { k: "20261028-033602_d2_deepforest_finetune_v4_s42", name: "DeepForest fine-tune (baseline)", cfg: "d2_deepforest_finetune.yaml", split: "v4", seed: 42, plat: "máy cục bộ (env.json: GeForce MX570)", ck: "best.ckpt (val loss)", note: BASE_V4 + " SGD lr 0,001, batch 8. Train lại seed 42 sau khi #3 lỗi." },
  { k: "20261028-041946_p_yolo26n_sahi_v4_optuna_s42", name: "YOLO26n V2-B (SAHI, m20)", cfg: "p_yolo26n_sahi.yaml, biến thể m20", split: "v4", seed: 42, plat: "AWS SageMaker", ck: "best.pt giai đoạn 2", note: "Thai cắt 2048 → 1024 chồng 40%, bỏ mảnh tán < 20%; YouTube tile 640 chồng 30%; lặp far + chinese 2 lần; mosaic ≤ 0,3; 2 giai đoạn; tham số từ Optuna." },
  { k: "20261028-043837_p_yolo26n_sahi_m30_v4_optuna_s42", name: "YOLO26n V2-A (SAHI, m30)", cfg: "p_yolo26n_sahi.yaml, biến thể m30", split: "v4", seed: 42, plat: "AWS SageMaker", ck: "best.pt giai đoạn 2", note: "Như #6 nhưng bỏ mảnh tán < 30%. A được chọn thay B vì val MAE 2,00 so với 2,23." },
  { k: "20261028-053109_p_yolo26n_sahi_m30_v4_optuna_s43", name: "YOLO26n V2-A (SAHI, m30)", cfg: "như #7", split: "v4", seed: 43, plat: "AWS SageMaker", ck: "best.pt giai đoạn 2" },
  { k: "20261028-053113_p_yolo26n_sahi_m30_v4_optuna_s44", name: "YOLO26n V2-A (SAHI, m30)", cfg: "như #7", split: "v4", seed: 44, plat: "AWS SageMaker", ck: "best.pt giai đoạn 2" },
  { k: "20261028-064343_d1_frcnn_r50fpn_v4_s43", name: "Faster R-CNN R50-FPN (baseline)", cfg: "d1_faster_rcnn_r50fpn.yaml", split: "v4", seed: 43, plat: "AWS SageMaker", ck: "best.ckpt", note: "Lần chạy bị dừng rồi resume; kết quả bất thường (mAP50 thấp hơn hẳn 2 seed kia). Vẫn giữ trong bảng v4 vì là bản chính thức của seed 43; chạy lại ở #13 để kiểm tra." },
  { k: "20261028-064423_d2_deepforest_finetune_v4_s43", name: "DeepForest fine-tune (baseline)", cfg: "d2_deepforest_finetune.yaml", split: "v4", seed: 43, plat: "AWS SageMaker", ck: "best.ckpt" },
  { k: "20261028-073156_d1_frcnn_r50fpn_v4_s44", name: "Faster R-CNN R50-FPN (baseline)", cfg: "d1_faster_rcnn_r50fpn.yaml", split: "v4", seed: 44, plat: "AWS SageMaker", ck: "best.ckpt" },
  { k: "20261028-074259_d1_frcnn_r50fpn_v4_s43", name: "Faster R-CNN R50-FPN – chạy lại seed 43", cfg: "d1_faster_rcnn_r50fpn.yaml", split: "v4", seed: 43, plat: "Kaggle, Tesla T4", ck: "best.ckpt", note: "Chạy lại để kiểm tra #10. **Không thay vào bảng v4** (chưa được người dùng duyệt). Số đo lấy từ bước đánh giá trong kernel (cùng lưới hậu xử lý), không phải lượt chấm lại sau sửa CLAHE (CLAHE không ảnh hưởng Faster R-CNN)." },
  { k: "20261029-032322_d2_deepforest_finetune_v4_s44", name: "DeepForest fine-tune (baseline)", cfg: "d2_deepforest_finetune.yaml", split: "v4", seed: 44, plat: "Kaggle, Tesla T4", ck: "best.ckpt" },
  { k: "20261102-144653_p_yolo26n_sahi_m30_v5_recipe_s42", name: "YOLO26n recipe v5 (AdamW)", cfg: "p_yolo26n_sahi_m30_recipe.yaml", split: "v4", seed: 42, plat: "Kaggle", ck: "best.pt giai đoạn 2", note: "Dựa trên V2-A; SGD → AdamW (gđ1 lr0 0,002, gđ2 0,001); mixup 0; patience 10." },
  { k: "20261102-145449_p_yolo26n_sahi_m30_v5_recipe_s43", name: "YOLO26n recipe v5 (AdamW)", cfg: "như #15", split: "v4", seed: 43, plat: "Kaggle", ck: "best.pt giai đoạn 2" },
  { k: "20261103-011101_p_yolo26n_sahi_m30_v5_recipe_s44", name: "YOLO26n recipe v5 (AdamW)", cfg: "như #15", split: "v4", seed: 44, plat: "Kaggle", ck: "best.pt giai đoạn 2" },
  { k: "20261126-110048_p_yolo26n_sahi_m30_v5_split5_s42", v5: true, name: "YOLO26n recipe v5 trên split v5", cfg: "p_yolo26n_sahi_m30_recipe.yaml + split_v5", split: "v5", seed: 42, plat: "Kaggle", ck: "chấm cả best.pt gđ 1 (bản chính của protocol_v5) và best.pt gđ 2 (ablation)" },
  { k: "20261126-110357_p_yolo26n_sahi_m30_v5_split5_s43", v5: true, name: "YOLO26n recipe v5 trên split v5", cfg: "như #18", split: "v5", seed: 43, plat: "Kaggle", ck: "như #18" },
  { k: "20261126-130330_p_yolo26n_sahi_m30_v5_split5_s44", v5: true, name: "YOLO26n recipe v5 trên split v5", cfg: "như #18", split: "v5", seed: 44, plat: "Kaggle", ck: "như #18" },
  { k: "20261127-105646_p_yolo26n_v6_A_s42", name: "YOLO26n v6 cấu hình A (1 giai đoạn) – **mô hình đề xuất**", cfg: "p_yolo26n_v6_A.yaml", split: "v6", seed: 42, plat: "Kaggle (TK1), T4", ck: "last.pt (epoch 40)", note: "1 giai đoạn, đóng băng 11 lớp, 40 epoch cố định, AdamW lr0 0,002, không dừng sớm." },
  { k: "20261127-110418_p_yolo26n_v6_B_s42", name: "YOLO26n v6 cấu hình B (2 giai đoạn) – thí nghiệm phụ", cfg: "p_yolo26n_v6_B.yaml", split: "v6", seed: 42, plat: "Kaggle (TK2), T4", ck: "last.pt (giai đoạn 2, epoch 25)", note: "Giai đoạn 1 đóng băng 15 epoch + giai đoạn 2 mở toàn bộ 25 epoch (lr0 0,0002); cùng ngân sách 40 epoch với A. Số test đọc SAU khi đã chọn A trên val." },
  { k: "20261127-155342_p_yolo26n_v6_A_s43", name: "YOLO26n v6 A", cfg: "như #21", split: "v6", seed: 43, plat: "Kaggle (TK1), T4", ck: "last.pt" },
  { k: "20261127-155355_d1_frcnn_r50fpn_v6_s42", name: "Faster R-CNN R50-FPN v6 (baseline)", cfg: "d1_faster_rcnn_r50fpn_v6.yaml", split: "v6", seed: 42, plat: "Kaggle (TK1), T4", ck: "best.ckpt = epoch 4", note: "Công thức v4 giữ nguyên; dừng sớm theo val mAP50 (patience 10); hậu xử lý core_nms như YOLO." },
  { k: "20261127-155520_d2_deepforest_finetune_v6_s42", name: "DeepForest fine-tune v6 (baseline)", cfg: "d2_deepforest_finetune_v6.yaml", split: "v6", seed: 42, plat: "Kaggle (TK2), T4", ck: "best.ckpt = epoch 8 (val loss)" },
  { k: "20261127-161255_p_yolo26n_v6_A_s44", name: "YOLO26n v6 A", cfg: "như #21", split: "v6", seed: 44, plat: "Kaggle (TK2), T4", ck: "last.pt", note: "Tốc độ đo trong kernel: 2,09 khung/s (T4)." },
  { k: "20261127-161358_d2_deepforest_finetune_v6_s44", name: "DeepForest fine-tune v6", cfg: "như #25", split: "v6", seed: 44, plat: "Kaggle (TK4), T4", ck: "best.ckpt = epoch 6, dừng ở epoch 16" },
  { k: "20261127-161504_d1_frcnn_r50fpn_v6_s43", name: "Faster R-CNN R50-FPN v6", cfg: "như #24", split: "v6", seed: 43, plat: "Kaggle (TK4), T4", ck: "best.ckpt = epoch 4, dừng ở epoch 14" },
  { k: "20261127-161758_d2_deepforest_finetune_v6_s43", name: "DeepForest fine-tune v6", cfg: "như #25", split: "v6", seed: 43, plat: "Kaggle (TK5), T4", ck: "best.ckpt = epoch 13, dừng ở epoch 23" },
  { k: "20261127-161851_d1_frcnn_r50fpn_v6_s44", name: "Faster R-CNN R50-FPN v6", cfg: "như #24", split: "v6", seed: 44, plat: "Kaggle (TK5), T4", ck: "best.ckpt = epoch 1, dừng ở epoch 11", note: "Checkpoint tốt nhất là epoch đầu (lr còn trong warmup 1.000 bước, 854 bước/epoch) → ngưỡng thai chạm biên 0,60, đếm thừa." },
  { k: "20261127-181726_d1_frcnn_r50fpn_v6_s43", dup: 28, name: "Faster R-CNN v6 – bản trùng seed 43", cfg: "như #24", split: "v6", seed: 43, plat: "Kaggle (TK1), T4", ck: "best.ckpt (cùng epoch với #28)", note: "Do CLI không hủy được kernel cũ. **Không dùng trong bảng cuối** (quy tắc: dùng bản xong trước). Kết quả KHÁC #28 → Faster R-CNN không tất định trên GPU." },
  { k: "20261127-183405_p_yolo26n_v6_A_s44", dup: 26, name: "YOLO26n v6 A – bản trùng seed 44", cfg: "như #21", split: "v6", seed: 44, plat: "Kaggle (TK1), T4", ck: "last.pt", note: "Không dùng trong bảng cuối. Kết quả **trùng khớp hoàn toàn** với #26 → YOLO tái lập được." },
  { k: "20261127-190014_d2_deepforest_finetune_v6_s43", dup: 29, name: "DeepForest v6 – bản trùng seed 43", cfg: "như #25", split: "v6", seed: 43, plat: "Kaggle (TK2), T4", ck: "best.ckpt", note: "Không dùng trong bảng cuối. Trùng khớp hoàn toàn với #29." },
  { k: "20261127-203650_d1_frcnn_r50fpn_v6_s44", dup: 30, name: "Faster R-CNN v6 – bản trùng seed 44", cfg: "như #24", split: "v6", seed: 44, plat: "Kaggle (TK1), T4", ck: "best.ckpt (cùng epoch với #30)", note: "Không dùng trong bảng cuối. Test MAE 2,594 so với 4,188 của #30 cùng seed → không tất định." },
];
META.forEach((m, i) => (m.no = i + 1));

module.exports = (h, add) => {
  const { P, B, H3, NOTE, T } = h;
  const get = (m, tag) => R[m.k + (tag ? "|" + tag : "")];
  const ep = (r) => {
    const e = r && r.epochs;
    if (!e || !Object.keys(e).length) return null;
    const s = [];
    if (e.stage1) s.push(`gđ 1 (đóng băng): chạy ${e.stage1.n} epoch, mAP50:95 val (Ultralytics, tile) tốt nhất ${f(e.stage1.best_map)} ở epoch ${e.stage1.best}`);
    if (e.final) s.push(`${e.stage1 ? "gđ 2 (mở toàn bộ)" : "1 giai đoạn"}: chạy ${e.final.n} epoch, mAP50:95 val tốt nhất ${f(e.final.best_map)} ở epoch ${e.final.best}`);
    return s.join("; ");
  };

  const tblV4 = (r) => {
    const g = (sp, gr) => (r.splits[sp] || {})[gr] || {};
    const cols = [["val", "all"], ["val", "near"], ["val", "far"], ["test", "all"], ["test", "near"], ["test", "far"]];
    const row = (lab, fn) => [lab, ...cols.map(([s, gr]) => fn(g(s, gr)))];
    return T(["Chỉ số", "Val tất cả", "Val near", "Val far", "Test tất cả", "Test near", "Test far"], [
      row("Số ảnh", (x) => x.n_images ?? "—"),
      row("GT tổng / dự đoán tổng", (x) => `${x.gt_total} / ${x.pred_total}`),
      row("TP / FP / FN", (x) => `${x.tp} / ${x.fp} / ${x.fn}`),
      row("Precision", (x) => f(x.precision)), row("Recall", (x) => f(x.recall)), row("**F1**", (x) => f(x.f1)),
      row("P / R / F1 ở conf 0,5 cố định", (x) => (x.fixed05 ? `${f(x.fixed05.precision)} / ${f(x.fixed05.recall)} / ${f(x.fixed05.f1)}` : "—")),
      row("mAP50", (x) => f(x.map50)), row("mAP50:95", (x) => f(x.map50_95)), row("mAP75", (x) => f(x.map75)),
      row("AP medium / AP large", (x) => `${fa(x.ap_medium)} / ${fa(x.ap_large)}`),
      row("**MAE**", (x) => f(x.mae)), row("RMSE", (x) => f(x.rmse)), row("bias", (x) => (x.bias >= 0 ? "+" : "") + f(x.bias)),
      row("MAPE", (x) => f(x.mape, 1) + "%"), row("Tỉ lệ ảnh đếm đúng", (x) => pct(x.exact_rate)),
    ], [2.4, 1, 1, 1, 1, 1, 1], 14);
  };
  const tblP = (r) => {
    const cols = [["val", "all"], ["val", "thai_lan"], ["val", "youtube"], ["test", "all"], ["test", "thai_lan"], ["test", "youtube"]];
    const g = (s, gr) => r.splits[s][gr];
    const row = (lab, fn) => [lab, ...cols.map(([s, gr]) => fn(g(s, gr)))];
    const yt = r.splits.val.youtube.n_images === 31 ? "Val YouTube (Images_4 + EEE)" : "Val YouTube (CCC)";
    return T(["Chỉ số", "Val tất cả", "Val thai_lan", yt, "Test tất cả", "Test thai_lan", "Test AAA"], [
      row("Số ảnh", (x) => x.n_images), row("GT tổng / dự đoán tổng", (x) => `${x.gt_total} / ${x.pred_total}`),
      row("TP / FP / FN", (x) => `${x.tp} / ${x.fp} / ${x.fn}`),
      row("Precision", (x) => f(x.precision)), row("Recall", (x) => f(x.recall)), row("**F1**", (x) => f(x.f1)),
      row("mAP50", (x) => f(x.map50)), row("mAP50:95", (x) => f(x.map50_95)), row("mAP75", (x) => f(x.map75)),
      row("AP large", (x) => fa(x.ap_large)),
      row("**MAE**", (x) => f(x.mae)), row("RMSE", (x) => f(x.rmse)), row("bias", (x) => (x.bias >= 0 ? "+" : "") + f(x.bias)),
      row("MAPE", (x) => f(x.mape, 1) + "%"), row("Tỉ lệ ảnh đếm đúng", (x) => pct(x.exact_rate)),
    ], [2.2, 1, 1, 1.15, 1, 1, 1], 14);
  };

  const RUN = (no) => {
    const m = META[no - 1];
    add(H3(`Mô hình #${m.no} – ${m.name}, seed ${m.seed} (split ${m.split})`));
    add(B(`Thư mục run: \`${m.k}\`; cấu hình: \`${m.cfg}\`; nơi train: ${m.plat}.`));
    if (m.fail) { add(B("**Không hoàn thành.** " + m.fail)); return; }
    if (m.note) add(B(m.note));
    if (m.ck) add(B("Checkpoint dùng để chấm: " + m.ck + "."));
    const tags = m.v5 ? ["v5 gđ1", "v5 gđ2"] : [null];
    tags.forEach((tag) => {
      const r = get(m, tag);
      const e = ep(r); if (e && tag !== "v5 gđ2") add(B("Số epoch: " + e + "."));
      if (r.post) add(B(`Hậu xử lý chọn trên val (theo MAE): ${r.post.method.toUpperCase()} IoU ${f(r.post.iou, 1)}, conf ${f(r.post.score_thr, 2)} (val MAE ${f(r.post.mae)}, F1 ${f(r.post.f1)}).`));
      if (r.chosen) add(B(`${tag ? "**" + (tag === "v5 gđ1" ? "Checkpoint giai đoạn 1" : "Checkpoint giai đoạn 2") + "** – h" : "H"}ậu xử lý chọn trên val: thai_lan (tiêu chí ${String(r.criterion.thai_lan || r.criterion).toUpperCase()}) ${POST(r.chosen.thai_lan)}; YouTube (tiêu chí ${String(r.criterion.youtube || r.criterion).toUpperCase()}) ${POST(r.chosen.youtube)}.`));
      add(r.post ? tblV4(r) : tblP(r));
    });
    add(NOTE(`Nguồn: outputs/${(get(m, m.v5 ? "v5 gđ1" : null) || {}).src || ""}${m.v5 ? " và final_protocol_v5/yolo_stage2" : ""}.`));
  };

  const OVERVIEW = () => {
    const rows = META.map((m) => {
      const r = get(m, m.v5 ? "v5 gđ1" : null);
      const t = r ? r.splits.test.all : null;
      const role = m.fail ? "lỗi, không có số" : m.dup ? `bản trùng của #${m.dup} (chỉ kiểm tái lập)` : m.k === "20261028-074259_d1_frcnn_r50fpn_v4_s43" ? "chạy lại kiểm tra #10" : m.split === "v6" ? (m.k.includes("_B_") ? "thí nghiệm phụ (2 giai đoạn)" : "**bảng cuối**") : m.split === "v5" ? "protocol_v5 (gđ1 chính, gđ2 ablation)" : "bảng v4 (Review 2)";
      const d = m.k.slice(6, 8) + "/" + m.k.slice(4, 6);
      return [String(m.no), d, m.name.replace(/ – \*\*mô hình đề xuất\*\*| – thí nghiệm phụ/, ""), m.split, String(m.seed), t ? f(t.mae) : "—", t ? f(t.f1) : "—", t ? f(t.map50) : "—", role];
    });
    add(T(["#", "Ngày", "Mô hình", "Split", "Seed", "Test MAE", "Test F1", "Test mAP50", "Vai trò"], rows, [0.4, 0.7, 3.1, 0.55, 0.55, 0.8, 0.75, 0.85, 2.2], 14));
    add(NOTE("Test của v4 (149 ảnh), v5 (138) và v6 (138, nhãn đã sửa) là các tập khác nhau → chỉ so được các dòng cùng split. Với v5, số trong bảng là checkpoint giai đoạn 1 (bản chính của protocol_v5); giai đoạn 2 xem ở từng mô hình. Ngày lấy theo dấu thời gian bắt đầu run."));
  };
  return { RUN, OVERVIEW, META };
};
