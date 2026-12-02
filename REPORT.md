# Báo cáo Day 18

Mã số: 2A202603024
Link fork GitHub: https://github.com/rifujin123/K5-L2-DAY18-LeTuanKhoi-2A202603024-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, NVIDIA Tesla T4.

## 1. Dữ liệu và rà nhãn

Sau khi chạy `labels`, 24 ảnh test có 109 box `car` và 29 box `person`. So với nhãn ban đầu, có 135 box giữ nguyên, 1 box chỉnh, 2 box thêm và 7 box xóa. Bên train có 30 ảnh, với 164 box `car` và 13 box `person`. Số box giữ, chỉnh, thêm và xóa lần lượt là 174, 1, 2 và 2.

Em xóa box `car` ở đáy ảnh `r019.jpg` và `r030.jpg` vì đó là nắp ca-pô xe gắn camera. Ảnh `r033.jpg` khó hơn. Khi phóng to người sát lề trái, phần giống bánh xe vẫn khó nhìn. Theo quy tắc của bài, nếu người đó đang đạp xe thì bỏ box `person`. Tập train dùng để chạy vẫn còn một số box ca-pô, ví dụ hai box ở đáy `r058.jpg`, nên nhãn train vẫn có lỗi.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 59.0

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 51.6 | 65.5 | 37.7 | 91.7 |
| synth_only | 41.0 | 50.2 | 31.9 | 100.0 |

Em lấy 100.0 trừ 41.0 ở hàng `synth_only`, ra gap 59.0 điểm. Ví dụ ở `r011.jpg`, mô hình bỏ sót xe tải thùng trắng bên trái. Dự đoán gần xe có độ tin cậy 0.012 và IoU 0.24. Ảnh thật có mặt đường sáng gắt, bóng cây và vệt phản chiếu ở đáy ảnh. Ánh sáng và bề mặt đường trong CARLA được dựng bằng mô phỏng. Hai bộ ảnh nhìn khác nhau khá rõ, còn số đo này chỉ cho biết chênh lệch chung giữa hai bộ. [Ảnh soát lỗi](results/synth_only_misses.jpg)

## 3. Quá trình thử nghiệm

Em thử bốn cấu hình theo thứ tự dưới đây. Mỗi lượt dùng 30 ảnh thật, seed 0, 400 bước, ảnh cỡ 480 và freeze 10 tầng đầu. Trong 448 ảnh CARLA, tất cả đều có người theo metadata. Em lọc thêm `min_car: 1` nên còn 231 ảnh có cả xe lẫn người. Tập lấy mẫu có cả ngày, đêm, mưa và sương. Cùng seed nên bộ 100 ảnh nằm trong bộ 200 ảnh. Ba lượt dùng 100 ảnh cũng lấy đúng cùng một danh sách ảnh.

- `mix200`. Thêm 200 ảnh CARLA để xem nhiều cảnh hơn có giúp mô hình trên ảnh thật không. AP50 đạt 55.5, hơn `real_only` 3.9 điểm. Lượt sau giảm số ảnh CARLA để tăng tỷ trọng ảnh thật.
- `mix100`. Giảm còn 100 ảnh CARLA. AP50 đạt 56.3, hơn `mix200` 0.8 điểm. Hai lượt augmentation tiếp theo dùng cùng bộ 100 ảnh để dễ so sánh.
- `mix100_flip`. Thêm lật ngang với xác suất 0.5 để xem đổi hướng xe và người có giúp mô hình nhận diện tốt hơn không. AP50 chung giảm xuống 54.9, còn `person` nhích từ 46.3 lên 46.5. Lượt kế tiếp giữ lật ngang để xem thêm mosaic thì kết quả thay đổi thế nào.
- `mix100_flip_mosaic`. Thêm mosaic với xác suất 0.5 để mô hình thấy vật thể ở nhiều vị trí trong ảnh. AP50 đạt 57.4, hơn lượt chỉ lật ngang 2.5 điểm và hơn `mix100` 1.1 điểm. So với lượt chỉ lật, `car` tăng từ 63.2 lên 70.1 và `person` giảm từ 46.5 xuống 44.7. Lượt này có điểm trung bình của hai lớp cao nhất.

Khi xem batch lật ngang, em thấy xe đỗ trong `r046.jpg` chuyển sang bên trái và box vẫn bám theo xe. Ở ô mosaic có tên `train-s-03-0034.jpg`, người và xe gần giữa ảnh còn nhìn rõ, box vẫn đúng vị trí. Một người sát mép trên chỉ còn thấy được một phần sau khi ghép. [Batch lật ngang](results/mix100_flip_batch.jpg) · [Batch mosaic](results/mix100_flip_mosaic_batch.jpg)

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 51.6 | 65.5 | 37.7 | 59.4 | 73.9 | 91.7 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 41.0 | 50.2 | 31.9 | 34.8 | 87.3 | 100.0 |
| mix100_flip_mosaic | 30+100+0 | 400 | 480 | 10 | 57.4 | 70.1 | 44.7 | 59.4 | 77.4 | 100.0 |
| mix100 | 30+100+0 | 400 | 480 | 10 | 56.3 | 66.3 | 46.3 | 58.0 | 71.4 | 99.8 |
| mix200 | 30+200+0 | 400 | 480 | 10 | 55.5 | 65.8 | 45.1 | 55.1 | 69.7 | 100.0 |
| mix100_flip | 30+100+0 | 400 | 480 | 10 | 54.9 | 63.2 | 46.5 | 57.2 | 74.5 | 95.8 |

Em chọn `mix100_flip_mosaic` vì đạt 57.4 AP50 trên ảnh thật, hơn `real_only` 5.8 điểm. Cột Aug bằng 0 vì cột này đếm bản sao offline. Lật ngang và mosaic chạy lúc train.

Em dùng cùng 24 ảnh thật để so kết quả và chọn cấu hình. Nếu đo trên một tập ảnh khác thì mức tăng có thể khác. Bài này cũng chỉ dùng một seed nên còn thiếu số đo dao động giữa các lần train.
