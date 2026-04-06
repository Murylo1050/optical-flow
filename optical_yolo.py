import cv2
import numpy as np
from ultralytics import YOLO

# =========================
# YOLO (modelo leve)
# =========================
model = YOLO("yolov8n.pt")

# Webcam
cap = cv2.VideoCapture(0)

ret, frame1 = cap.read()
prev_gray = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)

cv2.namedWindow("Detecção de Pessoas")

frame_count = 0
last_movements = {}

while True:
    ret, frame2 = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

    # =========================
    # DETECÇÃO COM YOLO
    # =========================
    # results = model(frame2, imgsz=320, verbose=False)
    results = model.track(frame2, persist=True, imgsz=320, verbose=False)
    boxes = []

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])

            # classe 0 = pessoa
            if cls != 0:
                continue

            # x1, y1, x2, y2 = map(int, box.xyxy[0])
            # boxes.append((x1, y1, x2 - x1, y2 - y1))
            if box.id is None:
                continue

            track_id = int(box.id[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            boxes.append((track_id, x1, y1, x2 - x1, y2 - y1))

    # =========================
    # CONTADOR DE FRAMES
    # =========================
    frame_count += 1
    new_movements = {}

    # =========================
    # TRACKING + FLOW
    # =========================
    # for i, (x, y, w, h) in enumerate(boxes):
    for (track_id, x, y, w, h) in boxes:

        dx, dy, velocidade = 0, 0, 0

        cv2.rectangle(frame2, (x, y), (x + w, y + h), (0, 255, 0), 2)

        padding = 10
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(frame2.shape[1], x + w + padding)
        y2 = min(frame2.shape[0], y + h + padding)

        if frame_count % 5 == 0:
            roi_prev = prev_gray[y1:y2, x1:x2]
            roi_gray = gray[y1:y2, x1:x2]

            if roi_prev.shape != roi_gray.shape or roi_prev.size == 0:
                dx, dy, velocidade = 0, 0, 0
            else:
                flow = cv2.calcOpticalFlowFarneback(
                    roi_prev, roi_gray,
                    None,
                    0.5, 2, 10, 2, 3, 1.1, 0
                )

                mag = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
                mask = mag > 0.5

                if np.any(mask):
                    dx = np.mean(flow[..., 0][mask])
                    dy = np.mean(flow[..., 1][mask])
                else:
                    dx, dy = 0, 0

                fps = cap.get(cv2.CAP_PROP_FPS) or 30
                velocidade = np.sqrt(dx**2 + dy**2) * fps
        else:
            # if track_id in last_movements:
            #     dx, dy, velocidade = last_movements[track_id]
            # else:
            #     dx, dy, velocidade = 0, 0, 0

            # suavização
            if track_id in last_movements:
                prev_dx, prev_dy, _ = last_movements[track_id]

                # inversão
                dot = dx * prev_dx + dy * prev_dy
                if dot < 0:
                    dx, dy = 0, 0

                # smoothing
                alpha = 0.7
                dx = alpha * prev_dx + (1 - alpha) * dx
                dy = alpha * prev_dy + (1 - alpha) * dy

            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            velocidade = np.sqrt(dx**2 + dy**2) * fps

            # threshold final
            if velocidade < 1.0:
                dx, dy, velocidade = 0, 0, 0
        # new_movements.append((dx, dy, velocidade))
        new_movements[track_id] = (dx, dy, velocidade)
        # =========================
        # VISUALIZAÇÃO
        # =========================
        cx = x + w // 2
        cy = y + h // 2

        cv2.arrowedLine(
            frame2,
            (cx, cy),
            (int(cx + dx * 10), int(cy + dy * 10)),
            (0, 0, 255),
            2
        )

        cv2.putText(
            frame2,
            f"v:{velocidade:.2f}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

    # salva movimentos para próximo frame
    last_movements = new_movements

    cv2.imshow("Detecção de Pessoas", frame2)

    prev_gray = gray

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()