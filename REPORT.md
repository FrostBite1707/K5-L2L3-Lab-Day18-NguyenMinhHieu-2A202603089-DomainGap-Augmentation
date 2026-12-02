# Báo cáo Day 18

Mã số: 2A202603089
Link fork GitHub: https://github.com/FrostBite1707/K5-L2L3-Lab-Day18-NguyenMinhHieu-2A202603089-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân (Linux), CPU (12th Gen Intel Core i7-12800H)

## 1. Dữ liệu và rà nhãn

Kết quả xuất nhãn từ lệnh `python scripts/lab.py labels`: tập `test_real` (24 ảnh) có **109 `car`**, **33 `person`** (so với gán sẵn: giữ nguyên 139, chỉnh 2, thêm 1, xóa 2); tập `real_train` (30 ảnh) có **141 `car`**, **14 `person`** (so với gán sẵn: giữ nguyên 149, chỉnh 0, thêm 6, xóa 28).

Model YOLO26x gán sẵn thường gắn nhầm hoặc gắn thừa các xe quá nhỏ ở cuối đường (kích thước nhỏ hơn 12×12 pixel) nên cần xóa khá nhiều ở tập train (28 box), chẳng hạn trên các khung hình nhiều xe ở xa như `r045.jpg` và `r059.jpg`. Ngược lại, model hay bỏ sót người đi bộ đứng trong bóng cây hoặc ở xa lề đường như trong `r051.jpg` và `r028.jpg`. Trường hợp khó quyết định nhất là các xe đỗ nối đuôi nhau bị che một phần thân hoặc bị cắt bởi mép khung hình (ví dụ `r015.jpg`, `r047.jpg`): cần ước lượng chính xác phần còn nhìn thấy để kéo box sát biên và mạnh dạn bỏ các vật thể quá mờ/nhỏ dưới ngưỡng 12×12 pixel.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 62.4

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 53.5 | 60.5 | 46.6 | 85.7 |
| synth_only | 37.2 | 46.5 | 28.0 | 99.6 |

Model `synth_only` đạt tới 99.6 AP50 trên tập ảnh mô phỏng nhưng tụt xuống chỉ còn 37.2 AP50 trên ảnh thật, tạo ra **domain gap lên tới 62.4 điểm AP50** (đặc biệt `person` chỉ đạt 28.0). Quan sát `results/synth_only_misses.jpg`: trong ảnh `r028.jpg`, hàng loạt ô tô nhỏ và người đi bộ ở khu vực bãi đỗ dưới bóng cây bị bỏ sót hoàn toàn (khung đỏ); trong ảnh `r015.jpg`, hai ô tô trắng đỗ sát mép phải bị che khuất một phần và người đi bộ bên lề trái cũng bị bỏ sót, model chỉ bắt được chiếc bán tải chính diện. Nguyên nhân chính là sự khác biệt rõ rệt về điều kiện ánh sáng và bối cảnh: ảnh thật ngoài đường có bóng râm gắt, độ tương phản cao và nhiều xe đỗ san sát hoặc bị cắt ở rìa ảnh, trong khi ảnh mô phỏng CARLA có ánh sáng phẳng hơn, vật thể tách bạch và ít tình huống chồng lấn phức tạp.

## 3. Quá trình thử nghiệm

* **`thu1` (trộn 30 ảnh thật + 200 ảnh synthetic, không augment, 400 bước):** Giả thuyết là thêm 200 ảnh mô phỏng sẽ giúp model học thêm đặc trưng hình dáng xe và người. Kết quả AP50 thật giảm xuống **50.6** (`car: 62.8`, `person: 38.5`), thấp hơn cả `real_only` (`53.5`). Lượng ảnh synthetic gấp gần 7 lần ảnh thật (200 so với 30) khiến gradient bị kéo lệch về domain mô phỏng, đồng thời các ảnh đêm/sương mù gây nhiễu cho lớp `person`. Quyết định cho lượt sau: giảm số lượng synthetic và lọc bỏ điều kiện thời tiết bất lợi.
* **`thu2` (trộn 30 ảnh thật + 100 ảnh synthetic lọc `night=0, fog=0`, không augment, 400 bước):** Giả thuyết là giảm synthetic xuống 100 ảnh ban ngày/trời quang sẽ giữ được lợi thế đa dạng mà không lấn át ảnh thật. Kết quả AP50 thật tăng mạnh lên **62.1** (`car: 66.1`, `person: 58.2`), vượt `real_only` +8.6 điểm. Quyết định cho lượt sau: giữ nguyên tập trộn 30+100 này và bật augmentation đơn giản.
* **`thu3` (augmentation đơn giản: `fliplr=0.5`, `hsv_v=0.3`, `scale=0.3`, `translate=0.1`, 400 bước):** Giả thuyết là biến đổi hình học và độ sáng nhẹ sẽ giúp model thích nghi tốt hơn với bóng râm và góc nhìn đa dạng trên ảnh thật. Kết quả đạt **66.2 AP50 thật** (`car: 69.0`, `person: 63.5`). Soát ảnh `results/thu3_batch.jpg` cho thấy các khung nhãn sau lật/thu phóng vẫn ôm sát xe và người một cách tự nhiên; trên `results/thu3_misses.jpg`, model đã bắt được hai xe trắng sát mép phải ở `r015.jpg` và xe tải ở làn giữa mà `synth_only` bỏ sót. Quyết định cho lượt sau: thử tiếp augmentation nâng cao để xem có cải thiện thêm vật thể nhỏ không.
* **`thu4` (augmentation nâng cao: `mosaic=0.8`, `mixup=0.15`, `offline` `copies=1` cho `synth` với `style="fda"`, `paste_car=2`, `paste_person=2`, 600 bước):** Giả thuyết là chuyển phong cách màu sang ảnh thật và dán thêm vật thể nhỏ sẽ giảm thêm domain gap. Kết quả AP50 thật chỉ đạt **62.0** (`car: 68.1`, `person: 56.0`), thấp hơn `thu3`. Quan sát `results/thu4_augmented.jpg` giải thích rõ nguyên nhân: `fda` tạo ra các quầng màu xanh/cầu vồng gắt ở vùng biên sáng tối trên ảnh synthetic, còn `paste_car`/`paste_person` đôi khi dán vật thể chồng lên thân xe buýt hoặc xe khác thiếu tự nhiên; thêm nữa `copies=1` tạo thêm 100 ảnh synthetic biến đổi làm tổng tỉ lệ synthetic tăng lại lên 200 so với 30 ảnh thật. Quyết định cho lượt sau: bỏ `paste_car/paste_person` và `mixup`, tăng lặp ảnh thật (`real=3`) để cân bằng lại tỉ lệ.
* **`thu5` (`real=3`, 100 synthetic lọc, `copies=1` `style="fda"`, `mosaic=0.8`, `imgsz=640`, `freeze=6`, 800 bước):** Giả thuyết là tăng lặp ảnh thật kết hợp `imgsz=640` và mở khóa tầng backbone (`freeze=6`) sẽ tăng độ chính xác cho vật nhỏ. Kết quả `car` đạt cao nhất (**73.6**) nhưng `person` tụt mạnh xuống **34.1**, kéo AP50 chung còn **53.8**. Kiểm tra `results/thu5_batch.jpg` cho thấy ảnh `fda` vẫn còn nhiễu màu mạnh và việc lặp 3 lần tập `real_train` (vốn chỉ có 14 nhãn `person` so với 141 `car`) khi mở khóa `freeze=6` làm model overfit vào lớp `car` trên tập train nhỏ.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 53.5 | 60.5 | 46.6 | 53.5 | 73.8 | 85.7 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 37.2 | 46.5 | 28.0 | 28.9 | 91.1 | 99.6 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 66.2 | 69.0 | 63.5 | 58.5 | 79.0 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 62.1 | 66.1 | 58.2 | 52.1 | 84.1 | 99.8 |
| thu4 | 30+100+100 | 600 | 480 | 10 | 62.0 | 68.1 | 56.0 | 54.9 | 78.8 | 100.0 |
| thu5 | 90+100+100 | 800 | 640 | 6 | 53.8 | 73.6 | 34.1 | 57.7 | 80.4 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 50.6 | 62.8 | 38.5 | 51.4 | 73.0 | 99.8 |

Cấu hình được chọn là **`thu3`**, đạt **66.2 AP50** trên tập `test_real` (`car: 69.0`, `person: 63.5`), cải thiện **+12.7 điểm AP50** so với baseline `real_only` (`53.5`) và **+29.0 điểm AP50** so với `synth_only` (`37.2`). Kết quả cho thấy khi kết hợp dữ liệu thật ít với dữ liệu mô phỏng, việc lọc bỏ ảnh synthetic khác biệt quá xa (`night=0, fog=0`), giữ tỉ lệ synthetic vừa phải (100 ảnh) và dùng augmentation đơn giản (`fliplr`, `hsv_v`, `scale`, `translate`) mang lại hiệu quả ổn định hơn các biến đổi phức tạp gây nhiễu màu hay dán vật thể thiếu tự nhiên.

**Giới hạn của bằng chứng:** Toàn bộ quá trình so sánh và chọn cấu hình `thu3` đều dựa trên cùng một tập `test_real` chỉ gồm 24 ảnh. Việc dùng chung một tập test nhỏ qua nhiều vòng thử nghiệm dễ tạo ra hiện tượng khớp ngầm (overfitting gián tiếp) vào phân bố của 24 ảnh này; đồng thời chênh lệch vài điểm AP50 có thể chịu ảnh hưởng từ tính ngẫu nhiên khi lấy mẫu ảnh synthetic theo seed mặc định (`seed=0`), nên mức cải thiện thực tế trên tập chấm riêng của Coach có thể chênh lệch so với con số +12.7 điểm trên `test_real`.
