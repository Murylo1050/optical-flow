#include <opencv2/opencv.hpp>
#include <opencv2/tracking.hpp>
#include <iostream>

using namespace cv;
using namespace std;

int main() {
    VideoCapture cap(0);

    if (!cap.isOpened()) {
        cout << "Erro ao abrir a camera" << endl;
        return -1;
    }

    Mat frame;

    // Espera pegar um frame válido
    while (frame.empty()) {
        cap >> frame;
    }

    // Seleciona ROI
    Rect bbox = selectROI("Selecione o objeto", frame);

    if (bbox.width == 0 || bbox.height == 0) {
        cout << "Nenhuma ROI selecionada" << endl;
        return -1;
    }

    // Cria tracker
    Ptr<Tracker> tracker = TrackerCSRT::create();
    tracker->init(frame, bbox);

    namedWindow("Tracking", WINDOW_NORMAL);

    while (true) {
        cap >> frame;

        if (frame.empty()) {
            cout << "Frame vazio!" << endl;
            break;
        }

        // Atualiza tracking
        bool ok = tracker->update(frame, bbox);

        if (ok) {
            // Caixa verde
            rectangle(frame, bbox, Scalar(0, 255, 0), 2);

            putText(frame, "Tracking OK",
                    Point(20, 40),
                    FONT_HERSHEY_SIMPLEX,
                    0.8, Scalar(0, 255, 0), 2);
        } else {
            putText(frame, "Tracking falhou",
                    Point(20, 40),
                    FONT_HERSHEY_SIMPLEX,
                    0.8, Scalar(0, 0, 255), 2);
        }

        imshow("Tracking", frame);

        char key = (char)waitKey(1);

        if (key == 27) break; // ESC
    }

    cap.release();
    destroyAllWindows();

    return 0;
}