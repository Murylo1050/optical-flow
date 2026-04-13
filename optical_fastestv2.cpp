#include <opencv2/opencv.hpp>
#include <iostream>
#include <map>
#include <cmath>
#include <vector>

// Inclui o cabeçalho oficial do NCNN para o YOLO-FastestV2
#include "yolo-fastestv2.h"

using namespace cv;
using namespace std;

struct Movement {
    float dx = 0.0f;
    float dy = 0.0f;
    float velocidade = 0.0f;
};

struct TrackedObj {
    int id;
    Rect box;
    Point2f centroid;
};

Point2f getCentroid(const Rect& box) {
    return Point2f(box.x + box.width / 2.0f, box.y + box.height / 2.0f);
}

int main() {
    // =========================
    // YOLO-FastestV2 (NCNN)
    // =========================
    yoloFastestv2 api;
    
    // Carrega a arquitetura e os pesos (certifique-se de que estão na pasta do executável)
    api.loadModel("yolo-fastestv2-opt.param", "yolo-fastestv2-opt.bin");

    VideoCapture cap(0);
    if (!cap.isOpened()) {
        cerr << "Erro ao abrir a webcam!" << endl;
        return -1;
    }

    Mat frame1, prev_gray;
    cap >> frame1;
    cvtColor(frame1, prev_gray, COLOR_BGR2GRAY);

    namedWindow("Deteccao de Pessoas", WINDOW_NORMAL);

    int frame_count = 0;
    map<int, Movement> last_movements;
    
    int next_track_id = 1;
    vector<TrackedObj> active_tracks;

    while (true) {
        Mat frame2, gray;
        cap >> frame2;
        if (frame2.empty()) break;

        cvtColor(frame2, gray, COLOR_BGR2GRAY);

        // =========================
        // DETECÇÃO COM NCNN
        // =========================
        std::vector<TargetBox> ncnn_boxes;
        
        // A mágica acontece em 1 linha. O NCNN lê, processa e aplica NMS sozinho.
        api.detection(frame2, ncnn_boxes);

        vector<Rect> boxes;
        
        // Converte as caixas do NCNN (TargetBox) para caixas do OpenCV (Rect)
        for (const auto& tb : ncnn_boxes) {
            // tb.cate == 0 é a classe Pessoa no COCO dataset
            if (tb.cate == 0 && tb.score > 0.45f) {
                int w = tb.x2 - tb.x1;
                int h = tb.y2 - tb.y1;
                boxes.push_back(Rect(tb.x1, tb.y1, w, h));
            }
        }

        // =========================
        // TRACKING SIMPLES
        // =========================
        vector<TrackedObj> current_tracks;
        for (Rect box : boxes) {
            Point2f centroid = getCentroid(box);
            
            int matched_id = -1;
            float min_dist = 50.0f;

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
        active_tracks = current_tracks;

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
            
            if (x2 <= x1 || y2 <= y1) continue; 
            
            Rect roi(x1, y1, x2 - x1, y2 - y1);

            if (frame_count % 5 == 0) {
                Mat roi_prev = prev_gray(roi);
                Mat roi_gray = gray(roi);

                if (!roi_prev.empty() && roi_prev.size() == roi_gray.size()) {
                    Mat flow;
                    calcOpticalFlowFarneback(roi_prev, roi_gray, flow, 0.5, 2, 10, 2, 3, 1.1, 0);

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
                if (last_movements.find(track_id) != last_movements.end()) {
                    float prev_dx = last_movements[track_id].dx;
                    float prev_dy = last_movements[track_id].dy;

                    float dot = dx * prev_dx + dy * prev_dy;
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
            putText(frame2, "ID:" + to_string(track_id), Point(x, y - 25), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(255, 255, 0), 2);
        }

        last_movements = new_movements;
        imshow("Deteccao de Pessoas", frame2);
        gray.copyTo(prev_gray);

        if (waitKey(1) == 27) {
            break;
        }
    }

    cap.release();
    destroyAllWindows();
    return 0;
}