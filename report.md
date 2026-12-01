# Báo cáo Day 17 · Đinh Quốc Việt · 2A202603885

Mọi số đo lấy từ `results.csv` và `diffusion.csv` do mã trong repo sinh ra (55.000 ảnh train, 2 epoch, CPU).

## 1. MLP và CNN: số tham số và val_acc

| Model | Params | val_acc (3 seed) | val_shift4 (3 seed) |
|---|---|---|---|
| raw_mlp (default) | 50.890 | 95.26 ± 0.37 | 27.85 ± 0.88 |
| cnn (w8-flatten) | 9.098 | 98.13 ± 0.14 | 60.46 ± 1.33 |

CNN ít hơn MLP **5,6 lần** tham số (9.098 so với 50.890) nhưng cao hơn **2,87 điểm phần trăm** val_acc (98.13 so với 95.26). Lý do là weight sharing: một kernel 3×3 chỉ có 27 trọng số nhưng được nhân với mọi ô của ảnh, nên một bộ lọc học được ở góc trên trái vẫn hoạt động ở góc dưới phải. MLP phải học riêng một trọng số cho từng cặp (pixel, hidden unit), nên tốn tham số hơn mà không tận dụng được tính lặp lại của nét chữ theo không gian; đó cũng là lý do CNN chịu dịch ảnh tốt hơn hẳn (60.46 so với 27.85).

## 2. Shuffle test: xáo pixel ở seed 0

| Model | val_acc gốc | val_acc xáo pixel | Chênh |
|---|---|---|---|
| raw_mlp | 94.90 | 95.28 | +0.38 |
| cnn | 98.22 | 94.68 | −3.54 |

MLP gần như không đổi vì nó không dùng vị trí pixel: đầu vào là vector 784 số, hoán vị chỉ đổi thứ tự cột, còn mạng vẫn tìm được bộ trọng số tương ứng. CNN giảm 3,54 điểm vì hai giả định của nó bị phá vỡ: (1) các pixel lân cận trong ô 3×3 thuộc cùng một nét — sai sau khi xáo; (2) cùng một kernel đúng cho mọi vị trí — cũng sai, vì hoán vị là một hoán vị cố định chứ không phải phép tịnh tiến. Kết quả cho thấy lợi thế quy nạp của CNN (vị trí tương đối giữa các pixel) vừa là sức mạnh khi đúng, vừa là điểm yếu khi bị vi phạm có hệ thống.

## 3. Các thay đổi ở seed 0 so với CNN gốc (cùng seed: val_acc 98.22, val_shift4 61.50)

Ngưỡng lọc: val_acc ≥ 97.72 (98.22 − 0.5).

| Model | Config | val_acc | val_shift4 | params | p95_ms | train_s | Qua ngưỡng |
|---|---|---|---|---|---|---|---|
| cnn | w8-flatten-aug2 | 98.00 | **90.98** | 9.098 | 0.491 | 33.5 | ✓ |
| cnn | w8-flatten-bn | 98.10 | 63.92 | 9.146 | 0.667 | 32.6 | ✓ |
| cnn_attn | default | 97.66 | 87.64 | 15.306 | 0.942 | 31.8 | ✓ |
| lstm | default | 96.78 | 48.98 | 24.714 | 0.464 | 9.9 | ✗ |
| vit | default | 93.26 | 52.26 | 19.594 | 1.253 | 30.0 | ✗ |

Đánh đổi với CNN gốc:

- **lstm** (kiến trúc khác, đọc ảnh từng hàng): train nhanh nhất (9,9 s, nhờ vòng lặp RNN của PyTorch) và tham số nhiều gấp 2,7 lần, nhưng val_shift4 thấp nhất trong nhóm qua ngưỡng-adjacent (48.98) — đọc tuần tự từng hàng 28 pixel khiến mạng phụ thuộc vào vị trí hàng của nét, nên chữ lệch dọc làm mất nhịp thời gian.
- **vit**: val_acc thấp nhất (93.26) với 2 epoch — self-attention cần nhiều epoch hơn CNN để học từ đầu, p95_ms đắt nhất (1,253 ms, gấp 2,9 lần CNN).
- **cnn_attn**: giữ gần đủ val_acc (97.66, sát ngưỡng) và đạt 87.64 shift4 — attention trên 49 vị trí 7×7 giúp "nhìn toàn khung" mà không cần vị trí chữ ở giữa, nhưng p95_ms gấp 2,2 lần CNN gốc và tham số gấp 1,7 lần.
- **aug2** (augmentation, không đổi kiến trúc): cùng số tham số, chỉ tốn thêm ~4 s train, val_shift4 tăng từ 61.50 lên 90.98. random_shift tạo ảnh chữ lệch ngẫu nhiên ngay lúc train, đúng với loại biến dạng mà phép đo shift4 kiểm tra.

Lượt ghép `lstm --augment 2` (không tính vào ba thay đổi bắt buộc) đạt val_shift4 80.72 — augmentation giúp LSTM khá nhiều (từ 48.98 lên 80.72) nhưng vẫn thua CNN+aug, và val_acc 96.60 dưới ngưỡng.

## 4. Cấu hình chọn

**Chọn: `cnn w8-flatten-aug2`** (`python train.py --model cnn --augment 2`). Lý do: duy nhất một thay đổi, không thêm tham số (vẫn 9.098), val_acc 98.00 giảm đúng 0,22 điểm (trong ngưỡng 0,5), và val_shift4 cao nhất (90.98).

Số đo qua ba seed, so với CNN gốc cùng cách tính:

| Config | val_acc | val_shift4 | test_acc | shift2_acc | shift4_acc | p95_ms | train_s |
|---|---|---|---|---|---|---|---|
| cnn w8-flatten-aug2 | 97.92 ± 0.08 | **90.12 ± 0.76** | 98.49 | 97.73 | 91.05 | 0.491 | 33.4 |
| cnn w8-flatten (gốc) | 98.13 ± 0.14 | 60.46 ± 1.33 | 98.44 | 95.23 | 62.91 | 0.432 | 29.1 |

test_acc của cấu hình chọn (98.49) còn cao hơn gốc (98.44): augmentation gần như "free lunch" trên tập này — mất 0,21 điểm val để đổi lấy 30 điểm chống dịch. Trên test, shift4_acc tăng từ 62.91 lên 91.05.

**Rủi ro khi dùng thực tế:** augmentation chỉ mô phỏng đúng dạng dịch ngẫu nhiên ±2 pixel với nền biết trước. Trong thực tế chữ số có thể bị cắt mép, xoay, scale khác nhau hoặc nền/sóng nhiễu khác MNIST, và val_shift4 ở đây đo đúng một phép dịch phải 4 pixel — model chưa được kiểm chứng với các biến dạng ngoài phân bố đã tăng cường; nếu dữ liệu thật lệch khỏi dạng đó, khoảng cách 90 so với 60 có thể thu hẹp đáng kể.

## 5. Bonus · Diffusion

U-Net 349.633 tham số, train 3 epoch (487,4 s CPU). Sinh 64 ảnh với DDIM (eta = 1), cùng seed:

| Số lần gọi mạng | Thời gian (s) | ms/call | Chất lượng |
|---|---|---|---|
| 200 | 10,65 | 53,3 | chữ số rõ, đa dạng |
| 20 | 1,16 | 58,1 | còn nhận diện được, nét xù |
| 5 | 0,26 | 53,0 | mờ, nhiều pixel lộn xộn |

Thời gian sinh tỉ lệ tuyến tính với số lần gọi mạng (10,65 / 1,16 / 0,26 ≈ 41 / 4,5 / 1) vì mỗi bước là một forward pass của cùng một U-Net (ms/call gần như không đổi: 53–58 ms). 20 bước là điểm cân bằng hợp lý giữa chất lượng và độ trễ trên model này; 5 bước phá vỡ trình tự khử nhiễu nên ảnh nát, nhưng vẫn cho thấy độ trễ giảm 41 lần — same trade-off như khi chọn kiến trúc ở trên: chất lượng đổi lấy thời gian suy luận.
