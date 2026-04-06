import cv2
import numpy as np

# Carrega classificador de pessoas (HOG + SVM)
hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

# Webcam
cap = cv2.VideoCapture(0)

# Primeiro frame
ret, frame1 = cap.read()
prev_gray = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)

frame_count = 0
boxes = []

cv2.namedWindow("Detecção de Pessoas")
# cv2.namedWindow("Optical Flow")


while True:
    ret, frame2 = cap.read()
    if not ret:
        break

  

    gray = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

    # =========================
    # DETECÇÃO DE PESSOAS
    # =========================
    frame_count += 1

    # if frame_count % 5 == 0:  # roda a cada 5 frames
    boxes, weights = hog.detectMultiScale(frame2, winStride=(8, 8))

    for (x, y, w, h) in boxes:
        # desenha bounding box
        cv2.rectangle(frame2, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # =========================
        # ROI (região da pessoa)
        # =========================
        # roi_prev = prev_gray[y:y+h, x:x+w]
        # roi_gray = gray[y:y+h, x:x+w]

        padding = 10

        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(frame2.shape[1], x + w + padding)
        y2 = min(frame2.shape[0], y + h + padding)

        roi_prev = prev_gray[y1:y2, x1:x2]
        roi_gray = gray[y1:y2, x1:x2]

        # evita erro em regiões inválidas
        if roi_prev.shape != roi_gray.shape or roi_prev.size == 0:
            continue

        # =========================
        # OPTICAL FLOW LOCAL
        # =========================
        flow = cv2.calcOpticalFlowFarneback(
            roi_prev, roi_gray,
            None,
            0.5, 2, 10, 2, 3, 1.1, 0
        )

        # =========================
        # VELOCIDADE E DIREÇÃO
        # =========================
        # dx = np.mean(flow[..., 0])
        # dy = np.mean(flow[..., 1])

        mag = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
        mask = mag > 0.5  # ignora movimento pequeno

        if np.any(mask):
            dx = np.mean(flow[..., 0][mask])
            dy = np.mean(flow[..., 1][mask])
        else:
            dx, dy = 0, 0

        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        velocidade = np.sqrt(dx**2 + dy**2) * fps
        angulo = np.arctan2(dy, dx) * 180 / np.pi

        # =========================
        # VISUALIZAÇÃO
        # =========================
        centro_x = x + w // 2
        centro_y = y + h // 2

        # vetor de movimento
        cv2.arrowedLine(
            frame2,
            (centro_x, centro_y),
            (int(centro_x + dx * 10), int(centro_y + dy * 10)),
            (0, 0, 255),
            2
        )

        # texto
        cv2.putText(
            frame2,
            f"v:{velocidade:.2f}",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2
        )

#     # =========================
#     # OPTICAL FLOW (Farneback)
#     # =========================

#     small_prev = cv2.resize(prev_gray, (0, 0), fx=0.5, fy=0.5)
#     small_gray = cv2.resize(gray, (0, 0), fx=0.5, fy=0.5)

#     flow = cv2.calcOpticalFlowFarneback(small_prev, small_gray, None, 0.5, 2, 10, 2, 3, 1.1, 0)

# #     flow = cv2.calcOpticalFlowFarneback(
# #     prev_gray, gray,
# #     None,
# #     0.5, 2, 10, 2, 3, 1.1, 0
# # )

#     # Converte flow em imagem colorida
#     mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])

#     # hsv = np.zeros_like(frame2)
#     hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
#     hsv[..., 1] = 255

#     hsv[..., 0] = ang * 180 / np.pi / 2
#     hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)

#     # flow_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
#     flow_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
#     flow_rgb = cv2.resize(flow_rgb, (frame2.shape[1], frame2.shape[0]))

    # =========================
    # MOSTRAR RESULTADOS
    # =========================
    cv2.imshow("Detecção de Pessoas", frame2)
    # cv2.imshow("Optical Flow", flow_rgb)

    # Atualiza frame anterior
    prev_gray = gray

    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()