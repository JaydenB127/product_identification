# 🛒 Retail Shelf Product Counter using YOLOv8 Tracking + ResNet18 Embeddings

Dự án này xây dựng một hệ thống **nhận diện – phân loại – đếm số chai trên kệ hàng** bằng cách kết hợp:

- **YOLOv8** để phát hiện + tracking đối tượng real-time  
- **ResNet18 Image Embeddings + KNN (cosine similarity)** để nhận dạng chính xác từng loại sản phẩm  
- **Streamlit UI** để chạy demo trực quan (highlight từng chai + bảng tóm tắt theo thời gian thực)

---

## 📌 Introduction

Trong ngành bán lẻ, việc theo dõi số lượng sản phẩm (facings) trên kệ là một phần quan trọng trong:

- Quản lý tồn kho  
- Kiểm soát trưng bày  
- Giảm thiếu hàng  
- Đảm bảo brand visibility  

Việc đếm bằng tay → **tốn thời gian**, **dễ sai**, **không realtime**.  
Dự án này giúp **tự động hóa toàn bộ** quá trình nhờ computer vision.

---

## ⚙️ Công nghệ sử dụng

### 🔶 1. YOLOv8 – Object Detection + Tracking  
YOLO thực hiện:

- Phát hiện bounding box của từng chai  
- Gán **Track ID** giúp phân biệt từng đối tượng  
- Đảm bảo **mỗi chai chỉ được đếm 1 lần**

Ưu điểm:

- Nhanh & real-time  
- Ổn định khi video rung nhẹ  
- Tracking chính xác  

---

### 🔶 2. Image Embeddings (ResNet18)

ResNet18 được dùng để trích xuất vector embedding (đặc trưng ảnh) từ mỗi crop của chai.

Embedding giúp:

- So sánh độ tương đồng giữa ảnh crop và **knowledge_base**
- Nhận dạng đúng loại sản phẩm:  
  *cocacola_pet, sprite_pet, fanta_pet, minute_maid, …*

Thêm sản phẩm mới rất đơn giản: chỉ cần thêm ảnh vào `knowledge_base`.

---

### 🔶 3. KNN Classification (Cosine Similarity)

Sau khi có embedding:

- Dùng **KNN (k=5)** theo metric: **cosine similarity**
- Tìm top-5 vector gần nhất
- Loại xuất hiện nhiều nhất → class final

Ưu điểm:

- Không cần training lại  
- Dễ mở rộng knowledge base  

---

## 🧠 Methodology (Pipeline)

Quy trình chạy của hệ thống:

### **1. YOLO Detect + Track**
- Phát hiện tất cả chai trong frame
- Gán track_id cho mỗi chai
- Track ID = giúp **đếm chính xác 1 lần / 1 chai**

---

### **2. Product Recognition (ResNet18 Embeddings)**
- Crop theo bounding box YOLO
- Convert sang embedding
- So sánh embedding với database (KNN)

Kết quả trả về:

- Loại sản phẩm
- Độ tin cậy (0 → 1)

---

### **3. Highlight + Summary Panel (Overlay lên video)**
Video output có:

✔ Viền vàng highlight từng chai  
✔ Tên sản phẩm + Track ID + Confidence  
✔ Panel góc trái:

- Tổng số chai đã đếm
- Số lượng theo từng loại
- Cập nhật realtime  

---

## 🧪 Testing Example

Video test cho thấy:

- YOLO detect chính xác từng chai  
- Track ID không bị duplicate  
- ResNet18 nhận dạng đúng brand  
- Viền vàng highlight rõ ràng  
- Summary panel cập nhật theo frame  

Output final gồm:

🎥 Video kết quả (đã overlay)  
📊 Bảng thống kê cuối cùng  

---

## 🚀 Streamlit Demo UI

Streamlit cung cấp giao diện trực quan:

- Upload video  
- Nhận diện → phân loại → đếm → xuất video  
- Xem tóm tắt realtime  
- Tải file kết quả (.avi)

- Chạy app:

- ```bash
- streamlit run main.py

## 
- Conclusions

- Hệ thống chứng minh rằng chúng ta có thể:

- Tự động nhận diện & đếm số sản phẩm trên kệ

- Nhận dạng chính xác brand-level

- Xây dựng pipeline realtime từ video

- Tích hợp UI để demo trực quan

## 🔮 Hướng phát triển:

- Tăng số lượng ảnh trong knowledge base

- Train YOLOv8-L hoặc X để tăng độ chính xác

- Lưu prediction vào database

- Build dashboard phân tích (PowerBI / Streamlit)

## 🔗 Tham khảo hữu ích

- YOLOv8 (Ultralytics)
https://github.com/ultralytics/ultralytics

- SKU110K Dataset
https://www.kaggle.com/datasets/thedatasith/sku110k-annotations

- TSNE Visualization
https://en.wikipedia.org/wiki/T-distributed_stochastic_neighbor_embedding
