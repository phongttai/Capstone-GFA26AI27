# Bài tham chiếu cho baseline Faster R-CNN: Ammar et al. (2021)

Trạng thái: ĐANG CÂN NHẮC (đề xuất, người dùng chưa chốt). Thông tin xác minh ngày 2026-10-26.

## Trích dẫn (đã xác minh trên PDF bản chính thức)
Ammar, A.; Koubaa, A.; Benjdira, B. Deep-Learning-Based Automated Palm Tree Counting and Geolocation in Large Farms
from Aerial Geotagged Images. *Agronomy* 2021, 11(8), 1458. https://doi.org/10.3390/agronomy11081458.
Bài báo đã qua bình duyệt (peer-reviewed), giấy phép CC BY 4.0.
Có một bản preprint cũ hơn (arXiv:2005.05269, 2020). Bản này chỉ có 217 ảnh và chỉ dùng Faster R-CNN, nên **không dùng số liệu của nó**.

## Dữ liệu
- Bài báo: 349 ảnh UAV (258 ảnh trang trại Al-Kharj, 91 ảnh khuôn viên PSU), 13.071 instance (11.150 palm, 1.921 other tree).
  Camera DJI FC6310 (4864×3648, 4096×2160) và FC220 (4000×3000). Chia ngẫu nhiên 80/20: train 279 ảnh, test 70 ảnh (Bảng 1).
- Kaggle `riotulab/aerial-images-of-palm-trees` do lab của tác giả đăng (cập nhật 2023-08-29).
  Có thư mục `train/` 279 ảnh và `test/` 70 ảnh, nhãn Pascal VOC XML, khớp với Bảng 1. Trang Kaggle yêu cầu trích dẫn bài trên.
- Mâu thuẫn cần ghi nhận: Data Availability Statement của bài ghi dữ liệu "không công khai". Kaggle ghi license "Unknown".
  Có thể dùng cho nghiên cứu nếu trích dẫn; không nên phân phối lại.

## Cấu hình Faster R-CNN (Bảng 2 của bài)
| Mục | Giá trị |
|---|---|
| Framework | TensorFlow Object Detection API (github.com/tensorflow/models/tree/master/research/object_detection) |
| Backbone | ResNet-50 |
| Input | giữ tỉ lệ; cạnh nhỏ 600 hoặc cạnh lớn 1024 |
| Tham số / FLOPs | 3.4×10^7 / 64 G |
| Learning rate | 3×10^-5 |
| Batch size | 1 |
| Số bước | 30.000 |
| Phần cứng | i9-9900K, 64 GB RAM, RTX 2080 Ti 11 GB, Ubuntu 16.04 |

Bài **không nêu**: checkpoint pretrained, augmentation, có dùng FPN hay không, ngưỡng confidence khi tính P/R, cách nội suy AP, seed.

## Metric và kết quả
- AP theo từng lớp tại IoU 0.5 / 0.6 / 0.7 / 0.8 / 0.9.
- "mAP" là trung bình **2 lớp và các IoU 0.5–0.9 bước 0.1**. Định nghĩa này khác mAP@0.5:0.95 của COCO.
- Có báo cáo P, R, F1, mean IoU và FPS tương đối (FPS tối đa 7.35).
- Faster R-CNN, lớp Palm, IoU 0.5: P 0.93, R 0.87, F1 0.90, AP 0.88, mean IoU 0.87.
  Lớp Other tree, IoU 0.5: AP 0.46.
  - CẦN KIỂM CHỨNG: các số này lấy từ chữ nhúng trong Hình 9/10 của PDF. Chúng được gán cho Faster R-CNN vì có FPS tương đối 1.0, mà bài viết nói Faster R-CNN nhanh nhất. Cần đối chiếu lại với hình gốc.
- Không có metric đếm (MAE/RMSE). Phần "đếm" trong bài dựa trên geolocation, không có đánh giá định lượng số đếm.

## Cách dùng đúng để so sánh
1. Tái hiện trên **dữ liệu và split của họ** (279/70, 2 lớp), giữ siêu tham số như Bảng 2, rồi so với số họ báo cáo.
   Mục đích là kiểm tra pipeline của mình, không phải để nói mô hình nào tốt hơn.
2. Áp dụng cùng pipeline cho dữ liệu dừa (`UAV/dataset_v2`).
3. Không đặt số trên dữ liệu dừa cạnh số của bài như thể hai số so sánh trực tiếp được: dataset, loài cây, số lớp và giao thức đều khác.

Nếu không dùng TF Object Detection API, kết quả là **tái triển khai**, không phải tái lập nguyên bản. Phải ghi rõ các điểm khác biệt (framework, FPN, checkpoint).

## Các ứng viên đã xem nhưng không chọn
- Iqbal et al. 2021, arXiv:2105.04356 (cây dừa): dùng Mask R-CNN, không phải Faster R-CNN.
- Worachairungreung et al. 2024, *J. Human, Earth, and Future* 5(4), DOI 10.28991/HEF-2024-05-04-02: Faster R-CNN cho dừa, nhưng chưa xác minh được dữ liệu có công khai không (trang bị chặn).
- Sudharsan et al. 2023 (Springer, chương sách): dataset GitHub không được nêu tên rõ, chưa xác minh.
- Rohe et al. 2024, arXiv:2412.11949 (đếm dừa từ drone): dùng YOLOv7, không phải Faster R-CNN, không thấy dữ liệu công khai.
