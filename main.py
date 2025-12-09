import cv2
from ultralytics import YOLO
import numpy as np

LABEL_MAP = {
    "dot": ":",
    "colon": ":",
    "0": "0","1": "1","2": "2","3": "3","4": "4",
    "5": "5","6": "6","7": "7","8": "8","9": "9"
}

def parse_time_from_detections(detect_result):
    # detect_result là results[0] cho image crop (tọa độ relative to crop)
    items = []
    for box in detect_result.boxes:
        # Lấy x1 của box (trong không gian crop)
        xyxy = box.xyxy[0].cpu().numpy()  # array([x1,y1,x2,y2])
        x1 = float(xyxy[0])
        cls = int(box.cls[0].cpu().numpy())
        label = LABEL_MAP.get(detect_result.names[cls], detect_result.names[cls])
        items.append((x1, label))
    if not items:
        return ""
    items.sort(key=lambda t: t[0])
    return "".join([t[1] for t in items])

def main():
    # load models (tên file đổi theo của bạn)
    crop_model = YOLO("crop2.pt")   # model detect vùng đồng hồ
    digit_model = YOLO("best.pt")   # model detect số

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        H, W = frame.shape[:2]

        # 1) detect clock (crop box)
        crop_res = crop_model(frame)[0]   # results[0]
        clock_box = None

        if len(crop_res.boxes) > 0:
            # chọn box có confidence cao nhất (boxes đã sắp xếp theo order model trả về không nhất thiết theo conf)
            # safer: tìm box có conf max
            best_idx = 0
            best_conf = -1.0
            for i, b in enumerate(crop_res.boxes):
                conf = float(b.conf[0]) if hasattr(b, "conf") else 1.0
                if conf > best_conf:
                    best_conf = conf
                    best_idx = i
            b = crop_res.boxes[best_idx].xyxy[0].cpu().numpy().astype(int)
            x1, y1, x2, y2 = b.tolist()

            # padding hiển thị to hơn (chỉ để hiển thị)
            display_pad = 40
            dx1 = max(0, x1 - display_pad)
            dy1 = max(0, y1 - display_pad)
            dx2 = min(W, x2 + display_pad)
            dy2 = min(H, y2 + display_pad)

            clock_box = (x1, y1, x2, y2)   # giữ box gốc cho detect
            # vẽ box HIỂN THỊ to hơn
            cv2.rectangle(frame, (dx1, dy1), (dx2, dy2), (0, 255, 0), 4)
            cv2.putText(frame, "CLOCK", (dx1, dy1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        time_str = ""

        # 2) Nếu có crop → detect digits TRÊN ROI GỐC (không resize)
        if clock_box is not None:
            x1, y1, x2, y2 = clock_box
            # tránh zero-size
            if x2 - x1 > 5 and y2 - y1 > 5:
                crop_img = frame[y1:y2, x1:x2].copy()  # copy để vẽ safe

                # Quan trọng: không resize crop_img trước khi đưa vào model
                det_res = digit_model(crop_img)[0]  # detector trả bbox relative to crop_img pixels

                # parse time
                time_str = parse_time_from_detections(det_res)

                # vẽ bounding box cho mỗi digit — chuyển từ tọa độ crop -> frame
                for box in det_res.boxes:
                    xyxy = box.xyxy[0].cpu().numpy()  # [x1,y1,x2,y2] trong không gian crop
                    bx1, by1, bx2, by2 = xyxy.astype(int).tolist()

                    # optional: shrink 1-2 px để không chạm sát crop display border
                    offset = 2
                    bx1 += offset; by1 += offset; bx2 -= offset; by2 -= offset

                    # map về frame coordinates
                    fx1 = x1 + bx1
                    fy1 = y1 + by1
                    fx2 = x1 + bx2
                    fy2 = y1 + by2

                    # vẽ box và label
                    cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), (255, 0, 0), 2)
                    cls = int(box.cls[0].cpu().numpy())
                    label = LABEL_MAP.get(det_res.names[cls], det_res.names[cls])
                    cv2.putText(frame, label, (fx1, fy1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,0,0), 2)

        # 3) Hiển thị TIME
        cv2.putText(frame, f"TIME: {time_str}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)

        cv2.imshow("Clock Reader", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
