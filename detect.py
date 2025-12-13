from ultralytics import YOLO
import cv2

LABEL_MAP = {
    "dot": ":",
    "colon": ":",
    "0": "0",
    "1": "1",
    "2": "2",
    "3": "3",
    "4": "4",
    "5": "5",
    "6": "6",
    "7": "7",
    "8": "8",
    "9": "9"
}

def parse_time_from_detections(result):
    boxes = result.boxes

    items = []
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0]
        cls = int(box.cls[0])
        label = result.names[cls]

        # Map colon label
        label = LABEL_MAP.get(label, label)

        items.append((float(x1), label))  # lưu (tọa độ X, label)

    # Nếu không detect gì
    if len(items) == 0:
        return ""

    # Sort theo X tăng dần -> trái sang phải
    items.sort(key=lambda i: i[0])

    # Ghép thành chuỗi thời gian
    time_str = "".join(item[1] for item in items)

    return time_str


def main():
    model = YOLO("best2.pt")   # weight bạn đã train

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Không mở được webcam!!!")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)
        result = results[0]

        # Lấy time từ YOLO
        time_str = parse_time_from_detections(result)

        # Vẽ bounding box
        annotated = result.plot()

        # Vẽ time lên trên
        cv2.putText(
            annotated,
            f"TIME: {time_str}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3
        )

        cv2.imshow("Clock Reader", annotated)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
