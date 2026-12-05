# MNIST Model Lab trên GitHub Pages

Trang tĩnh nằm trong `docs/`. Trong GitHub repository, chọn **Settings → Pages → Deploy from a branch → main → /docs**. Trang đọc `docs/data/cnn.json`, `vit.json`, `resnet18.json`; mỗi lần train xong sẽ ghi đè file tương ứng. Commit và push các file JSON mới để cập nhật trang.

Chạy từ thư mục gốc, với `.venv` đã kích hoạt:

```powershell
python CNN/run.py
python ViT/run.py
python ResNet18/run.py
```

ResNet18 có thêm tùy chọn `--pretrained` để tải trọng số ImageNet. Trước khi train một mô hình, trang sẽ hiển thị "Chưa có dữ liệu" cho mô hình đó. Do trang dùng `fetch`, hãy mở qua GitHub Pages hoặc một HTTP server cục bộ; mở trực tiếp file `index.html` có thể bị trình duyệt chặn tải JSON.
