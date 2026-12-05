# ResNet18 trên MNIST

Chạy từ thư mục gốc của dự án bằng Python trong `.venv`:

```powershell
.\.venv\Scripts\python.exe -m ResNet18.run
```

Khi đã kích hoạt `.venv`, cũng có thể chạy `python ResNet18/run.py`.

Thêm `--pretrained` nếu muốn dùng trọng số ImageNet của torchvision (lần đầu cần tải trọng số). Mặc định ResNet18 học từ đầu, không tải trọng số.

Ảnh MNIST 28×28 một kênh được đổi thành RGB ba kênh, resize thành 224×224, chuyển sang tensor trong khoảng [0, 1], rồi chuẩn hóa bằng mean/std ImageNet. Model dùng ResNet18 của torchvision và thay lớp `fc` cuối bằng lớp 10 đầu ra. Dữ liệu train được chia 54.000 train / 6.000 validation; tập test 10.000 ảnh được đánh giá sau khi chọn epoch tốt nhất theo validation loss.

Có thể đặt `--epochs` và `--batch-size` để điều chỉnh thời gian chạy và bộ nhớ GPU.
