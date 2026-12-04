# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO) cho baseline và mọi vòng. Cấu hình giữ nguyên: 50 epoch, `imgsz=640`, `freeze=23`, seed 19.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh từ ba đoạn ghi R04, R05, R06 (mỗi đoạn 10 ảnh). Tổng 109 box: `car` 84, `truck` 10, `pedestrian` 15. Test được chốt ở commit `Chot bo test` trước mọi kết quả, SHA-256 `ea0a4ae97bf77e4abcba8e06e17ecb9f42ecf98313a3f3d553715b2744ef7505` khớp ở cả 4 lần đo.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng `al.py init --seed 42`, giữ nguyên danh sách gợi ý. Công cụ trải đều theo đoạn ghi: R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh, R10 2 ảnh, các ảnh cùng đoạn cách nhau ≥ 3 giây. Tôi giữ danh sách vì mục tiêu vòng 0 là phủ nhiều tình huống (ngã tư, đường khu dân cư, xe đỗ) thay vì chọn theo cảm tính. Nhãn vòng 0 có 51 box (`car` 39, `truck` 6, `pedestrian` 6). 4 ảnh không có vật đạt tiêu chí và được duyệt với 0 box: d19_039, d19_155, d19_195, d19_278.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Không thêm quy ước ngoài guideline. Các ca hay gặp xử lý đúng bảng trường hợp khó: pickup kéo rơ-moóc chỉ gán pickup là `car`, không gán rơ-moóc (test d19_220). Thùng rác lớn ven đường không gán (test d19_267). Khi rà lại sau khi có kết quả, tôi phát hiện test d19_220 có một lỗi nhãn: chiếc xe con màu trắng ở bên trái (box 69,158–109,180) bị gán nhầm thành `pedestrian`. Theo quy tắc, tôi giữ nguyên test đã chốt và chỉ ghi nhận lỗi này ở mục 4.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.616 | 0.816 | 0.734 | 0.773 | 0.848 | 0.290 | 0.710 |
| round0 | 20 | 0.694 | 0.866 | 0.771 | 0.816 | 0.913 | 0.495 | 0.672 |
| round1 | 35 | 0.682 | 0.843 | 0.789 | 0.815 | 0.900 | 0.477 | 0.668 |
| round2 | 50 | 0.697 | 0.837 | 0.798 | 0.817 | 0.889 | 0.539 | 0.662 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 61 / 8 / 6 / 12 / 9 | d19_192 (độ bất định 0,92, 9 box ở conf ≥ 0,05): ngã tư nắng gắt, bóng đổ đậm, nhiều xe nhỏ ở xa quanh cột đèn và một người đứng sát cột, nên conf các box nằm quanh 0,5. d19_191 (0,92) cùng đoạn ghi, tình huống tương tự. |
| round2 | 15 / 15 | 28 / 3 / 2 / 6 / 10 | d19_019 (0,75, 6 box): chỗ chắn tàu, xe trắng thân cao nằm sau xe con màu bạc và bị cột, biển báo che một phần, model phân vân giữa `car` và `truck`. Bên phải có các xe rất nhỏ ở xa, sát ngưỡng 16 px. |

Không chạy vòng 3. `selections/round3.txt` và `prelabels/round3.xml` do vòng 2 sinh ra được giữ lại theo yêu cầu nộp bài.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) mAP50 tăng từ 0,616 (baseline) lên 0,694 sau round0 (+0,078), giảm nhẹ ở round1 (0,682) rồi đạt 0,697 ở round2. Phần lớn mức tăng đến ngay ở round0 với 20 ảnh. Hai vòng active learning (+30 ảnh) chỉ thêm khoảng +0,003 mAP50 so với round0. Recall vẫn tăng đều (0,734 → 0,771 → 0,789 → 0,798), nhưng precision giảm từ 0,866 (round0) xuống 0,837 (round2).
- **Lớp cải thiện nhiều nhất và lớp kém nhất:**
  - `truck` cải thiện nhiều nhất: AP50 0,290 → 0,539 (+0,249). Baseline COCO hay gọi pickup/SUV là truck: 7 lỗi `car`→`truck` trên d19_024, d19_037, d19_049, d19_084, d19_184, d19_220, d19_280. Sau round0 chỉ còn 1 lỗi loại này (d19_220). Nhãn train dạy model ranh giới pickup = `car` theo guideline. Round2 tìm thêm được 1 truck (TP 5 → 6).
  - `pedestrian` kém nhất và giảm qua các vòng: AP50 0,710 → 0,662, recall 0,533 → 0,400 (TP 8 → 6 trên 15 box). Tổng nhãn train chỉ có 10 box pedestrian (round0: 6, round1: 4, round2: 0). Đầu phát hiện được train lại trên dữ liệu gần như toàn xe nên dần quên lớp người mà COCO vốn làm tốt.
  - `car` đạt đỉnh ở round0 (0,913) rồi giảm nhẹ còn 0,889. Recall car tăng (0,869 → 0,893) nhưng FP car tăng từ 6 lên 10.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi)
  - *Bỏ sót* (FN round2 = 19): d19_266 sót cả 3 người đứng cạnh chiếc xe mở cốp, có vali. Giả thuyết: người đứng sát và chồng lên thân xe, có người đang cúi, trong khi tập train có rất ít pedestrian và không có cảnh nào tương tự. Các FN còn lại chủ yếu là xe ở xa cao 16–23 px (d19_035, d19_123, d19_145, d19_168), sát ngưỡng kích thước nên khó cho model `n` ở 640 px.
  - *Nhận nhầm* (FP round2 = 14): d19_267 model đoán `truck` (conf 0,62) cho dãy thùng rác lớn ven đường (384,151–453,212). Lỗi này lặp lại ở mọi vòng train. Giả thuyết: khối hộp tối, cao, đứng sát lề giống thân sau xe tải, và chưa có ảnh train nào có thùng rác để model học là nền. Ví dụ thứ hai: d19_220 model đoán `truck` (0,59) cho rơ-moóc do pickup kéo, vì rơ-moóc có bánh và khung giống thùng xe tải.
  - *Lỗi do nhãn test*: d19_220 có một "nhận nhầm" `pedestrian`→`car` (conf 0,90). Xem ảnh thì đó là chiếc xe con màu trắng, nghĩa là dự đoán của model đúng và nhãn test sai. Lỗi nhãn này làm FN pedestrian và FP car đều thêm 1. Tôi không sửa test sau khi đã thấy kết quả.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - Vòng 0 trải đều 7 đoạn ghi và có 4 ảnh trống.
  - Model chọn ảnh đông xe và có nhiều box conf trung bình: round1 trung bình 5,8 box/ảnh so với 2,6 box/ảnh ở round0, không có ảnh trống. Ảnh model chọn cũng dồn vào ít đoạn hơn: round1 có 6/15 ảnh từ R07, round2 có 6/15 ảnh từ R01.
  - Độ bất định của ảnh được chọn giảm từ 0,77–0,92 (round1) xuống 0,50–0,75 (round2), cho thấy model tự tin hơn trên pool.
  - Ảnh model chọn gần như không có người: round2 có 0 pedestrian. Tiêu chí chỉ đo độ bất định của box đã phát hiện, nên vật bị sót hoàn toàn (như người) không kéo ảnh lên. Vì vậy active learning không sửa được điểm yếu lớn nhất là `pedestrian`.
  - Ở round2, số box bị xóa (10) nhiều hơn số box thêm (6). Pre-label của model round1 chủ yếu thừa box (xe quá nhỏ, khối xe đỗ xa) hơn là sót box.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**
  - Test chỉ gồm R04, R05, R06, còn pool không có ảnh nào từ ba đoạn này. Kết quả đo khả năng tổng quát sang đoạn ghi mới, nhưng chỉ trên 3 bối cảnh.
  - `truck` có 10 box và `pedestrian` có 15 box. Một box đúng hay sai làm AP50 lớp đó đổi vài điểm phần trăm. Mức chênh 0,003–0,015 mAP50 giữa round0, round1 và round2 nằm trong mức nhiễu này, nên tôi không kết luận vòng nào thật sự tốt hơn round0.
  - Test có ít nhất một nhãn sai đã biết (d19_220) và đã khóa, nên số liệu pedestrian/car bị lệch nhẹ.
  - Mỗi vòng chỉ train một lần với seed 19. Không có nhiều seed để ước lượng phương sai.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Dừng sau round2, đủ phạm vi rubric. `models/final.pt` là model round2 (mAP50 0,697, cao nhất trong bảng).
  - Nếu có thêm hai giờ:
    1. Báo lỗi nhãn d19_220 và đề xuất một test mới chốt lại trước khi đo tiếp, thay vì sửa test hiện tại.
    2. Thêm ảnh có người từ pool vào vòng sau (chọn theo lớp hoặc trộn ngẫu nhiên với bất định) để chặn việc pedestrian giảm dần.
    3. Thêm vài ảnh có thùng rác và rơ-moóc làm mẫu âm cho `truck`.
    4. Chạy vòng 3 và train lại mỗi vòng với 2–3 seed để xem chênh lệch mAP50 có vượt mức nhiễu không.
