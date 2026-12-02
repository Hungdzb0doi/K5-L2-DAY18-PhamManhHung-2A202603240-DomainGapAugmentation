# Báo cáo Day 18

Mã số: 2A202603240
Link fork GitHub: https://github.com/Hungdzb0doi/K5-L2-DAY18-PhamManhHung-2A202603240-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Kaggle (GPU T4 x2)

## 1. Dữ liệu và rà nhãn

Kết quả rà nhãn từ lệnh `python scripts/lab.py labels` cho thấy tập `test_real` (24 ảnh) có 100 `car` và 26 `person` (so với nhãn gán sẵn: giữ nguyên 120, chỉnh 3, thêm 3, xóa 20); tập `real_train` (30 ảnh) có 139 `car` và 10 `person` (giữ nguyên 143, chỉnh 2, thêm 4, xóa 32). Có thể thấy tập train thật bị lệch lớp rất mạnh vì chỉ có 10 mẫu `person`.

Lỗi gán sẵn phổ biến nhất của YOLO26x là nhận nhầm phần mũi nắp ca-pô/táp-lô của chính xe gắn camera ở mép dưới khung hình thành `car` (xuất hiện dày đặc ở `r045.jpg`, `r047.jpg`, `r050.jpg`, `r019.jpg`, `r030.jpg`), gán nhầm người đi xe đạp hoặc vật nhỏ thành `person` (`r011.jpg`, `r012.jpg`), và bỏ sót một số người đi bộ hoặc xe ở xa (`r021.jpg`, `r058.jpg`, `r073.jpg`). Một trường hợp khó quyết định là các xe ở rất xa và bị che khuất một phần gần ngưỡng 12×12 pixel như ở `r060.jpg` và `r027.jpg`, cần phóng to kỹ để giữ đúng những vật còn nhận diện rõ hình dáng và bám sát phần nhìn thấy.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 63.0

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 39.4 | 59.4 | 19.4 | 75.2 |
| synth_only | 32.5 | 41.0 | 23.9 | 95.5 |

Mô hình `synth_only` đạt 95.5 AP50 trên ảnh mô phỏng nhưng tụt mạnh xuống 32.5 AP50 trên ảnh thật (domain gap lên tới 63.0 điểm, Recall chỉ còn 27.0%). Khi xem `results/synth_only_misses.jpg`, ở ảnh `r028.jpg` mô hình bỏ sót toàn bộ vật thể kể cả chiếc bán tải trắng rất lớn bị cắt góc ở mép phải, các xe đỗ trong vùng bóng râm và người đi bộ sang đường; tương tự, ở `r019.jpg` mô hình bỏ sót xe bán tải chạy ngay trước mặt dưới bóng cây tối cùng nhiều người đi bộ nhỏ bên vỉa hè trái, còn `r021.jpg` bị bỏ sót cả xe lẫn người trong cảnh ngược sáng. Nguyên nhân chính là ảnh camera hành trình thật có độ tương phản gắt, ngược sáng, bóng râm đậm, phản chiếu kính lái và nhiều xe bán tải/xe tải bị che khuất, trong khi ảnh mô phỏng CARLA có ánh sáng đều, bề mặt sạch và ít nhiễu hơn nhiều. Ngoài ra, `real_only` có AP50 `person` rất thấp (19.4, thậm chí kém `synth_only` là 23.9) do tập train thật chỉ có 10 mẫu `person`.

## 3. Quá trình thử nghiệm

- **Lượt 1 (`thu1`):** Giả thuyết là trộn thêm 200 ảnh mô phỏng với 30 ảnh thật (`real: 1`, `synth.count: 200`, chưa augmentation) sẽ bù thiếu mẫu `person` và tăng AP50 trên ảnh thật. Kết quả AP50 thật tăng từ 39.4 lên 49.4 (+10.0 điểm), trong đó `car` lên 68.4 và `person` lên 30.4. Quyết định tiếp theo là thử giảm số lượng ảnh mô phỏng để kiểm tra xem ít ảnh synth hơn có giảm nhiễu domain gap không.
- **Lượt 2 (`thu2`):** Giữ nguyên mọi tham số của `thu1`, chỉ giảm `synth.count` từ 200 xuống 100. Kết quả AP50 thật giảm từ 49.4 xuống 47.2 (`person` giảm từ 30.4 xuống 26.9). Do đó quyết định giữ mức 200 ảnh synthetic làm nền cho các lượt augmentation tiếp theo.
- **Lượt 3 (`thu3` — augmentation đơn giản):** Trên nền `thu1`, bật riêng augmentation đơn giản lúc train (`fliplr: 0.5`, `hsv_h: 0.015`, `hsv_s: 0.5`, `hsv_v: 0.4`, `translate: 0.1`, `scale: 0.4`) với giả thuyết biến đổi ánh sáng/màu sắc và tỷ lệ sẽ giúp mô hình chịu được bóng râm và vật nhỏ ngoài đời thực. Kết quả AP50 thật tiếp tục tăng lên 51.6 (+12.2 so với `real_only`), riêng `person` tăng lên 34.7 và Recall lên 54.8%.
- **Lượt 4 (`thu4` — augmentation nâng cao với offline trên synth):** Từ `thu3`, bật thêm `mosaic: 0.8` và tạo thêm 1 bản sao offline cho 200 ảnh synth (`apply_to: "synth"`, `style: "fda"`, `blur: 1.0`, `noise: 12`, `jpeg: 35`, `paste_car: 2`, `paste_person: 3`). Kết quả AP50 thật tụt xuống 48.6 (giảm 3.0 điểm so với `thu3`). Khi soát `results/thu4_augmented.jpg`, thấy rõ phép `fda` trên các ảnh ban đêm tạo vệt sáng loang lổ giả tạo phủ lên người đi bộ và mặt đường, đồng thời ô tô cắt dán đôi khi đè lên thân xe buýt phi lý; ngoài ra việc nhân thêm 200 ảnh synth làm tỷ lệ ảnh thật bị loãng chỉ còn 30/430 (~7%) trong khi vẫn giữ 400 bước.
- **Lượt 5 (`thu5` — lọc ảnh synth ban ngày, cân bằng tỷ lệ ảnh thật, `mosaic` nhẹ và nâng `imgsz: 640`):** Rút kinh nghiệm từ `thu4`, mình bỏ offline nặng, lọc ảnh synth chỉ giữ điều kiện ban ngày không sương (`night: 0, fog: 0`, `count: 200` trong tổng 224 ảnh hợp lệ) cho khớp với đường thật, lặp ảnh thật `real: 4` (120 lượt ảnh thật) để không bị loãng, giữ bộ augmentation của `thu3` kèm `mosaic: 0.5`, và tăng `imgsz: 640`, `iterations: 600` để nhận diện rõ xe/người ở xa. Soát `results/thu5_batch.jpg` thấy ảnh ghép mosaic sắc nét, khung nhãn bám chặt vật thể; kết quả AP50 thật tăng vọt lên 70.7 (`car`: 81.8, `person`: 59.5, Recall: 71.4%, Precision: 77.6%). Soát `results/thu5_misses.jpg` cho thấy các xe lớn và người đi bộ bị bỏ sót ở `r028.jpg`, `r019.jpg`, `r020.jpg` trước đây đã được phát hiện gần như đầy đủ.
- **Lượt 6 (`thu6` — thử offline dán vật thể lên ảnh thật):** Từ `thu5`, thử tạo thêm 1 bản sao offline cho 30 ảnh thật (`apply_to: "real"`, `brightness: 0.25`, `contrast: 0.25`, `paste_car: 1`, `paste_person: 3`) với kỳ vọng bổ sung thêm mẫu `person` trên nền đường thật. Tuy nhiên kết quả giảm xuống 62.2 (`person` tụt từ 59.5 xuống 44.6). Soát `results/thu6_augmented.jpg` thấy người và xe cắt từ simulator khi dán vào vùng bóng râm hoặc mặt đường chói nắng bị lệch ánh sáng và thiếu bóng tiếp đất tự nhiên, khiến mô hình học nhầm tín hiệu giả. Vì vậy mình loại bỏ `thu6` và chốt `thu5`.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 39.4 | 59.4 | 19.4 | 50.0 | 70.0 | 75.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 32.5 | 41.0 | 23.9 | 27.0 | 81.0 | 95.5 |
| thu5 | 120+200+0 | 600 | 640 | 10 | 70.7 | 81.8 | 59.5 | 71.4 | 77.6 | 100.0 |
| thu6 | 120+200+30 | 600 | 640 | 10 | 62.2 | 79.9 | 44.6 | 67.5 | 74.6 | 100.0 |
| thu3 | 30+200+0 | 400 | 480 | 10 | 51.6 | 68.6 | 34.7 | 54.8 | 69.7 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 49.4 | 68.4 | 30.4 | 53.2 | 78.8 | 99.6 |
| thu4 | 30+200+200 | 400 | 480 | 10 | 48.6 | 64.6 | 32.7 | 53.2 | 74.4 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 47.2 | 67.6 | 26.9 | 51.6 | 73.9 | 100.0 |

Cấu hình đã chọn là **`thu5`**, đạt **70.7 AP50** trên 24 ảnh thật, cải thiện **+31.3 điểm AP50** so với mốc `real_only` (39.4), trong đó `car` tăng từ 59.4 lên 81.8 (+22.4) và `person` tăng từ 19.4 lên 59.5 (+40.1). Kết quả cho thấy việc lọc ảnh mô phỏng đúng điều kiện ánh sáng ban ngày (`night: 0, fog: 0`), giữ cân bằng tỷ lệ ảnh thật (`real: 4`), kết hợp augmentation vừa phải (`fliplr`, `hsv`, `translate`, `scale`, `mosaic: 0.5`) và tăng độ phân giải `imgsz: 640` hiệu quả hơn nhiều so với biến đổi offline nặng hoặc cắt dán vật thể 3D dễ gây nhiễu ánh sáng.

Giới hạn của bằng chứng là toàn bộ 6 lượt thử nghiệm đều được so sánh và lựa chọn dựa trên cùng một tập 24 ảnh `test_real` có kích thước nhỏ (chỉ gồm 100 `car` và 26 `person`), nên vẫn tồn tại rủi ro chọn cấu hình hơi thiên lệch theo đặc thù của 24 ảnh này (selection bias) và độ dao động điểm giữa các lần chạy (theo seed) có thể chưa phản ánh hoàn toàn hiệu năng trên tập chấm riêng rộng và đa dạng hơn.
