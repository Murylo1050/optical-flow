cmake_minimum_required(VERSION 3.10)
project(YoloFlowTracker)

find_package(OpenCV REQUIRED core imgproc highgui videoio dnn video)

add_executable(YoloFlowTracker optical_yolo.cpp)

target_link_libraries(YoloFlowTracker ${OpenCV_LIBS})