from ultralytics import YOLO
import cv2

def parse_time_from_detections(result, min_digits=4):
    """
    Lấy đúng 4 chữ số (0-9), bỏ qua dot/colon.
    Nếu detect dư số -> chọn 4 số có confidence cao nhất.
    Sau đó sort trái->phải và tự chèn ':' ở giữa.
    """
    boxes = result.boxes
    digits = []

    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0]
        cls = int(box.cls[0])
        label = result.names[cls]
        conf = float(box.conf[0])

        # CHỈ lấy các số 0-9
        if label.isdigit():
            x_center = float((x1 + x2) / 2)
            digits.append((x_center, conf, label))

    if len(digits) < min_digits:
        return ""

    # Lấy 4 số tự tin nhất nếu detect dư
    digits.sort(key=lambda t: t[1], reverse=True)  # theo conf giảm dần
    digits = digits[:4]

    # Sort lại theo vị trí X để ghép trái->phải
    digits.sort(key=lambda t: t[0])

    d = [t[2] for t in digits]
    return f"{d[0]}{d[1]}:{d[2]}{d[3]}"


def main():
    model = YOLO("best3.pt")  # weight bạn train

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Không mở được webcam!!!")
        return

    last_good_time = ""  # để chống nhấp nháy khi thiếu số

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)
        result = results[0]

        # Parse time (bỏ dot/colon, tự chèn ':')
        time_str = parse_time_from_detections(result)

        # Nếu lần này đọc được thì cập nhật, không thì giữ time cũ
        if time_str:
            last_good_time = time_str

        # Vẽ bounding box (vẫn vẽ tất cả class YOLO detect ra)
        annotated = result.plot()

        # Vẽ time lên trên
        cv2.putText(
            annotated,
            f"TIME: {last_good_time}",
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
