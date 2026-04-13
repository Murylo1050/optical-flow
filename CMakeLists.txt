cmake_minimum_required(VERSION 3.10)
project(YoloFlowTrackerFastest)

# ATENÇÃO: Substitua pelo caminho real onde o seu NCNN foi instalado no Passo 1
set(ncnn_DIR "/home/murylo/teste/ncnn/build/install/lib/cmake/ncnn")

find_package(ncnn REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core highgui imgproc videoio video)

# Compila o seu main e a classe helper do NCNN juntos
add_executable(YoloFlowTrackerFastest optical_fastestv2.cpp yolo-fastestv2.cpp)

target_include_directories(YoloFlowTrackerFastest PRIVATE 
    "/home/murylo/teste/ncnn/build/install/include/ncnn"
    "/home/murylo/teste/ncnn/build/install/include"
)

# Linka as bibliotecas
target_link_libraries(YoloFlowTrackerFastest ncnn ${OpenCV_LIBS})