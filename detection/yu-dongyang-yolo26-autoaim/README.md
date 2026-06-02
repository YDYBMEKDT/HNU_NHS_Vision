YOLO26 自瞄识别接入说明

提交人

Yu Dongyang

提交内容

本提交为 YOLO26 装甲板识别模型接入现役自瞄工程的适配代码。主要目标是将 YOLO26 模型输出转换为原自瞄系统可以直接使用的 "std::list<auto_aim::Armor>"，并尽量保留现役 "auto_aim_debug_mpc" 的相机、云台、MPC、通信、显示和开火逻辑。

文件位置

本次提交内容位于：

detection/yu-dongyang-yolo26-autoaim/sp_vision_25-main

主要文件

sp_vision_25-main/tasks/auto_aim/yolo26_detector.hpp
sp_vision_25-main/tasks/auto_aim/yolo26_detector.cpp
sp_vision_25-main/src/auto_aim_debug_mpc_yolo26.cpp
sp_vision_25-main/assets/yolo26.onnx
sp_vision_25-main/configs/standard9.yaml
sp_vision_25-main/CMakeLists.txt
sp_vision_25-main/tasks/auto_aim/CMakeLists.txt

主要改动

1. 新增 Yolo26Detector

新增 "Yolo26Detector"，用于将 YOLO26 模型接入现有自瞄系统。

主要功能：

- 使用 OpenVINO 加载 "assets/yolo26.onnx"
- 输入尺寸为 640x640
- 对输入图像进行 letterbox 预处理
- 输出接口为：

std::list<auto_aim::Armor> detect(const cv::Mat& img);

2. YOLO26 输出到 Armor 的适配

YOLO26 输出的关键点顺序为：

TL, BL, BR, TR

原自瞄解算模块需要的装甲板四点顺序为：

TL, TR, BR, BL

因此在 "yolo26_detector.cpp" 中进行了关键点重排：

pts = {kp[0], kp[3], kp[2], kp[1]};

同时，YOLO26 的 36 类输出也被转换为旧自瞄系统中的：

color
name
type

其中类别分组为：

0-8    Blue
9-17   Red
18-26  Neutral
27-35  Purple

每组内部类别为：

0=G, 1=1, 2=2, 3=3, 4=4, 5=5, 6=O, 7=Bs, 8=Bb

"type" 映射规则：

label == 1、7、8 视为 big
其余包括 outpost(label == 6) 视为 small

3. 新增 auto_aim_debug_mpc_yolo26 入口

新增：

src/auto_aim_debug_mpc_yolo26.cpp

该文件基于现役可运行的 "auto_aim_debug_mpc.cpp"，只替换识别器部分：

原识别器：

auto_aim::YOLO yolo(config_path, true);
auto armors = yolo.detect(img);

替换为：

auto_aim::Yolo26Detector detector("assets/yolo26.onnx");
auto armors = detector.detect(img);

其余相机、云台、MPC planner、通信、显示和开火逻辑尽量保持原样。

4. CMake 修改

修改了：

sp_vision_25-main/CMakeLists.txt
sp_vision_25-main/tasks/auto_aim/CMakeLists.txt

主要改动：

- "tasks/auto_aim/CMakeLists.txt" 中加入 "yolo26_detector.cpp"
- 根目录 "CMakeLists.txt" 中新增编译目标：

auto_aim_debug_mpc_yolo26

该目标的链接库保持与原 "auto_aim_debug_mpc" 一致。

编译命令

在小电脑或目标 Linux 环境中进入工程目录：

cd sp_vision_25-main
rm -rf build
cmake -S . -B build
cmake --build build --target auto_aim_debug_mpc_yolo26 -j1

运行命令

./build/auto_aim_debug_mpc_yolo26 configs/standard9.yaml
