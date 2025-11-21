import streamlit as st
import cv2
import os
import sys
import tempfile
import numpy as np
from PIL import Image
from collections import Counter

from ultralytics import YOLO
from sklearn.neighbors import NearestNeighbors

# ================================================================
# 1. PATH SETUP
# ================================================================
ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
MODELS = os.path.join(ROOT, "models")
KB_PATH = os.path.join(ROOT, "data", "knowledge_base", "crops", "object")

sys.path.append(SRC)

from img2vec_resnet18 import Img2VecResnet18


# ================================================================
# 2. HÀM CLASSIFY SẢN PHẨM (FIX: Resize + unknown)
# ================================================================
def classify_product(crop_bgr, img2vec, knn, classes):
    """
    crop_bgr: ảnh BGR từ OpenCV (crop chai)
    trả về: (tên sản phẩm, độ tin cậy)
    """
    # Resize về 224x224 chuẩn ResNet
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(crop_rgb)
    pil_img = pil_img.resize((224, 224), Image.Resampling.LANCZOS)
    
    vec = img2vec.getVec(pil_img)

    dists, idx = knn.kneighbors([vec])
    nearest_labels = [classes[i] for i in idx[0]]

    product, count = Counter(nearest_labels).most_common(1)[0]
    confidence = count / len(nearest_labels)
    
    # Unknown nếu conf thấp
    if confidence < 0.65:
        return "unknown", confidence
    
    return product, confidence


# ================================================================
# 3. LOAD MODEL + KNOWLEDGE BASE (FIX: Error nếu KB rỗng)
# ================================================================
@st.cache_resource
def load_yolo():
    model_path = os.path.join(MODELS, "best.pt")
    return YOLO(model_path)


@st.cache_resource
def load_knn():
    kb_paths = []
    for root_path, dirs, files in os.walk(KB_PATH):
        for f in files:
            if f.lower().endswith(".jpg"):
                kb_paths.append(os.path.join(root_path, f))
    
    if not kb_paths:
        st.error("❌ Knowledge base rỗng! Vui lòng thêm ảnh vào data/knowledge_base.")
        return None, None, None
    
    img2vec = Img2VecResnet18()
    embeddings = []
    classes = []

    for p in kb_paths:
        img = Image.open(p).convert("RGB")
        vec = img2vec.getVec(img)
        img.close()

        cls = os.path.basename(os.path.dirname(p))
        classes.append(cls)
        embeddings.append(vec)

    knn = NearestNeighbors(n_neighbors=5, metric="cosine")
    knn.fit(embeddings)

    return img2vec, knn, classes


yolo = load_yolo()
img2vec, knn, classes = load_knn()

if img2vec is None:  # Dừng nếu KB rỗng
    st.stop()


# ================================================================
# 4. STREAMLIT UI
# ================================================================
st.title("🥤 AI Đếm Số Chai Nước — YOLOv8 Tracking + ResNet18")
st.write("Upload video → Hệ thống nhận diện & đếm **mỗi chai một lần** bằng Track ID, kèm highlight + summary.")


# ================================================================
# 5. UPLOAD VIDEO
# ================================================================
video_file = st.file_uploader("🎬 Upload video", type=["mp4", "avi", "mov", "mkv"])

if video_file is not None:

    # Lưu file tạm
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tfile.write(video_file.read())
    input_path = tfile.name

    # Đặt tên output luôn khác input
    base, _ = os.path.splitext(input_path)
    output_path = base + "_output.mp4"  # FIX: mp4

    st.video(video_file)

    if st.button("🚀 Bắt đầu xử lý video"):
        st.info("⏳ Đang xử lý, vui lòng chờ...")

        try:
            cap = cv2.VideoCapture(input_path)

            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            # FIX: Codec mp4v cho .mp4 nhỏ
            out = cv2.VideoWriter(
                output_path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (w, h)
            )

            counted_ids = set()        # lưu các track_id đã đếm
            product_counter = Counter()  # đếm số chai theo từng loại

            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            processed = 0
            progress = st.progress(0)

            # ================================================================
            # 6. XỬ LÝ VIDEO FRAME-BY-FRAME (FIX: Thresholds cho YOLO)
            # ================================================================
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # YOLO detect + track (FIX: thêm conf, iou)
                results = yolo.track(frame, persist=True, conf=0.35, iou=0.5)[0]

                # Frame YOLO đã vẽ box mặc định
                frame = results.plot()

                # Duyệt từng object
                for box in results.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    track_id = int(box.id) if box.id is not None else None

                    crop = frame[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue

                    product, conf = classify_product(crop, img2vec, knn, classes)

                    # Đếm tránh trùng ID (chỉ đếm nếu có track_id hợp lệ)
                    if track_id is not None and track_id not in counted_ids:
                        counted_ids.add(track_id)
                        if conf >= 0.65:
                            product_counter[product] += 1
                        else:
                            product_counter["unknown"] += 1

                    # ============ HIGHLIGHT — VIỀN VÀNG =============
                    color = (0, 255, 255) if conf >= 0.65 else (0, 0, 255)  # Vàng nếu OK, đỏ nếu unknown
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 4)
                    cv2.rectangle(frame, (x1+4, y1+4), (x2-4, y2-4), color, 2)

                    label = f"{product} #{track_id} ({conf:.2f})"
                    cv2.putText(frame, label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                # ============ SUMMARY PANEL (Top-Left) =============
                panel_w = 260
                panel_h = 50 + max(1, len(product_counter)) * 25

                cv2.rectangle(frame, (10, 10), (10 + panel_w, 10 + panel_h), (0, 0, 0), -1)
                cv2.rectangle(frame, (10, 10), (10 + panel_w, 10 + panel_h), (255, 255, 255), 2)

                cv2.putText(frame, "SUMMARY", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                y_offset = 70
                cv2.putText(
                    frame,
                    f"Total: {sum(product_counter.values())}",
                    (20, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2,
                )

                y_offset += 30
                for product, qty in product_counter.items():
                    cv2.putText(
                        frame,
                        f"{product}: {qty}",
                        (20, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 255, 255),
                        2,
                    )
                    y_offset += 25

                # Ghi frame cuối cùng (đã có highlight + summary)
                out.write(frame)

                processed += 1
                progress.progress(processed / max(1, frame_count))

            cap.release()
            out.release()

            st.success("🎉 Xử lý hoàn tất!")

            # Xem video kết quả
            st.video(output_path)

            # Kết quả đếm chai dạng text trong UI
            st.subheader("📊 Kết quả đếm chai:")
            for product, qty in product_counter.items():
                st.write(f"- **{product}**: {qty}")

            # Nút tải video
            with open(output_path, "rb") as f:
                st.download_button("⬇️ Tải video kết quả", data=f, file_name="output.mp4")  # FIX: tên mp4

        except Exception as e:
            st.error(f"❌ Lỗi xử lý: {str(e)}. Vui lòng thử video khác hoặc kiểm tra file model/data.")