#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>
#include <map>
#include <cmath>
#include <vector>

using namespace cv;
using namespace std;

// Estrutura para salvar a movimentação anterior
struct Movement {
    float dx = 0.0f;
    float dy = 0.0f;
    float velocidade = 0.0f;
};

// Estrutura para o nosso rastreador simples
struct TrackedObj {
    int id;
    Rect box;
    Point2f centroid;
};

// Função auxiliar para calcular o centro de um retângulo
Point2f getCentroid(const Rect& box) {
    return Point2f(box.x + box.width / 2.0f, box.y + box.height / 2.0f);
}

int main() {
    // =========================
    // YOLO (OpenCV DNN)
    // =========================
    // Carrega o modelo ONNX (certifique-se de ter exportado antes)
    dnn::Net net = dnn::readNetFromONNX("yolov8n.onnx");
    
    // Tenta usar CUDA se disponível, caso contrário roda na CPU
    net.setPreferableBackend(dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(dnn::DNN_TARGET_CPU);

    VideoCapture cap(0);
    if (!cap.isOpened()) {
        cerr << "Erro ao abrir a webcam!" << endl;
        return -1;
    }

   

    
   

    Mat frame1, prev_gray;
    cap >> frame1;
    cvtColor(frame1, prev_gray, COLOR_BGR2GRAY);

    namedWindow("Deteccao de Pessoas");
   

    int frame_count = 0;
    map<int, Movement> last_movements;
    
    // Variáveis para o nosso Tracker Simples
    int next_track_id = 1;
    vector<TrackedObj> active_tracks;

    while (true) {
        Mat frame2, gray;
        cap >> frame2;
        if (frame2.empty()) break;

        cvtColor(frame2, gray, COLOR_BGR2GRAY);

        // =========================
        // DETECÇÃO COM YOLO
        // =========================
        Mat blob;
        dnn::blobFromImage(frame2, blob, 1.0 / 255.0, Size(320, 320), Scalar(), true, false);
        net.setInput(blob);
        
        vector<Mat> outputs;
        net.forward(outputs, net.getUnconnectedOutLayersNames());

        // O YOLOv8 gera uma matriz do tipo [1, 84, N_boxes]
        // Precisamos reformatar para [N_boxes, 84] para facilitar a leitura
        Mat outMat = outputs[0].reshape(1, outputs[0].size[1]); 
        Mat transposed;
        transpose(outMat, transposed);

        vector<Rect> boxes;
        vector<float> confidences;

        for (int i = 0; i < transposed.rows; ++i) {
            float* data = transposed.ptr<float>(i);
            float confidence = data[4]; // Índice 4 corresponde à classe 0 (Pessoa)

            

            if (confidence > 0.7f) { // Threshold de confiança
                float cx = data[0];
                float cy = data[1];
                float w = data[2];
                float h = data[3];

                // Escala de volta para o tamanho do frame original (já que a entrada foi 320x320)
                float x_scale = (float)frame2.cols / 320.0f;
                float y_scale = (float)frame2.rows / 320.0f;

                int left = int((cx - 0.5f * w) * x_scale);
                int top = int((cy - 0.5f * h) * y_scale);
                int width = int(w * x_scale);
                int height = int(h * y_scale);

                 

                boxes.push_back(Rect(left, top, width, height));
                confidences.push_back(confidence);
            }
        }

        // Non-Maximum Suppression para remover caixas sobrepostas
        vector<int> indices;
        dnn::NMSBoxes(boxes, confidences, 0.45f, 0.4f, indices);

        // =========================
        // TRACKING SIMPLES
        // =========================
        vector<TrackedObj> current_tracks;
        for (int idx : indices) {
            Rect box = boxes[idx];
            Point2f centroid = getCentroid(box);
            
            // Associa à caixa anterior mais próxima
            int matched_id = -1;
            float min_dist = 50.0f; // Distância máxima para considerar o mesmo objeto

            for (const auto& track : active_tracks) {
                float dist = norm(centroid - track.centroid);
                if (dist < min_dist) {
                    min_dist = dist;
                    matched_id = track.id;
                }
            }

            if (matched_id == -1) {
                matched_id = next_track_id++;
            }

            current_tracks.push_back({matched_id, box, centroid});
        }
        active_tracks = current_tracks; // Atualiza para o próximo frame

        // =========================
        // CONTADOR E OPTICAL FLOW
        // =========================
        frame_count++;
        map<int, Movement> new_movements;
        double fps = cap.get(CAP_PROP_FPS);
        if (fps <= 0) fps = 30.0;

        for (const auto& track : active_tracks) {
            int track_id = track.id;
            int x = track.box.x;
            int y = track.box.y;
            int w = track.box.width;
            int h = track.box.height;

            float dx = 0, dy = 0, velocidade = 0;

            rectangle(frame2, track.box, Scalar(0, 255, 0), 2);

            int padding = 10;
            int x1 = max(0, x - padding);
            int y1 = max(0, y - padding);
            int x2 = min(frame2.cols, x + w + padding);
            int y2 = min(frame2.rows, y + h + padding);
            Rect roi(x1, y1, x2 - x1, y2 - y1);

            if (frame_count % 5 == 0) {
                Mat roi_prev = prev_gray(roi);
                Mat roi_gray = gray(roi);

                if (!roi_prev.empty() && roi_prev.size() == roi_gray.size()) {
                    Mat flow;
                    calcOpticalFlowFarneback(roi_prev, roi_gray, flow, 0.5, 2, 10, 2, 3, 1.1, 0);

                    // Separa o flow em X e Y, e calcula magnitude
                    Mat flow_parts[2];
                    split(flow, flow_parts);
                    Mat mag, angle;
                    cartToPolar(flow_parts[0], flow_parts[1], mag, angle);

                    Mat mask = mag > 0.5f;
                    
                    if (countNonZero(mask) > 0) {
                        dx = (float)mean(flow_parts[0], mask)[0];
                        dy = (float)mean(flow_parts[1], mask)[0];
                    }

                    velocidade = sqrt(dx * dx + dy * dy) * fps;
                }
            } else {
                // Suavização (mesma lógica do seu Python)
                if (last_movements.find(track_id) != last_movements.end()) {
                    float prev_dx = last_movements[track_id].dx;
                    float prev_dy = last_movements[track_id].dy;

                    float dot = dx * prev_dx + dy * prev_dy; // dx e dy são 0 aqui inicialmente
                    if (dot < 0) {
                        dx = 0; dy = 0;
                    }

                    float alpha = 0.7f;
                    dx = alpha * prev_dx + (1.0f - alpha) * dx;
                    dy = alpha * prev_dy + (1.0f - alpha) * dy;
                }

                velocidade = sqrt(dx * dx + dy * dy) * fps;

                if (velocidade < 1.0f) {
                    dx = 0; dy = 0; velocidade = 0;
                }
            }

            new_movements[track_id] = {dx, dy, velocidade};

            // =========================
            // VISUALIZAÇÃO
            // =========================
            int cx = x + w / 2;
            int cy = y + h / 2;

            arrowedLine(frame2, Point(cx, cy), Point(cx + (int)(dx * 10), cy + (int)(dy * 10)), Scalar(0, 0, 255), 2);

            string text = format("v:%.2f", velocidade);
            putText(frame2, text, Point(x, y - 10), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 255, 0), 2);
        }

        last_movements = new_movements;
        imshow("Deteccao de Pessoas", frame2);
        gray.copyTo(prev_gray);

        if (waitKey(1) == 27) { // Pressionou ESC
            break;
        }
    }

    cap.release();
    destroyAllWindows();
    return 0;
}