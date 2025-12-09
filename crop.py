from ultralytics import YOLO
import cv2

def main():
    # Load model crop
    model = YOLO("crop2.pt")   # đổi tên thành file bạn train ra

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Không mở được webcam 😭")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Chạy model crop
        results = model(frame)[0]

        # Vẽ bounding box
        annotated = results.plot()

        cv2.imshow("Crop Test", annotated)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
