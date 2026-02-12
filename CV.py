import cv2
from ultralytics import YOLO
import numpy as np
from shapely.geometry import Point, Polygon

# Load model
model = YOLO("yolov8n.pt")

# Open webcam (0) or video file
cap = cv2.VideoCapture("video2.mp4")
# Get video properties
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


fourcc = cv2.VideoWriter_fourcc(*'MJPG')
out = cv2.VideoWriter("output.avi", fourcc, 20, (w, h))



# Define ROI polygon (example coordinates – adjust!)
roi = Polygon([(100,100), (540,100), (540,380), (100,380)])

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, persist=True, tracker="bytetrack.yaml")

    count = 0
    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy()

        for box, track_id, cls in zip(boxes, ids, classes):
            if int(cls) == 0:  # person class
                x1, y1, x2, y2 = box
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)

                if roi.contains(Point(cx, cy)):
                    count += 1
                    cv2.circle(frame, (cx, cy), 5, (0,255,0), -1)

    # Draw ROI
    pts = np.array(roi.exterior.coords, np.int32)
    cv2.polylines(frame, [pts], True, (255,0,0), 2)

    cv2.putText(frame, f"People Waiting: {count}", (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
    
    out.write(frame)

    cv2.imshow("Bus Stop Counter", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
out.release()
cv2.destroyAllWindows()
