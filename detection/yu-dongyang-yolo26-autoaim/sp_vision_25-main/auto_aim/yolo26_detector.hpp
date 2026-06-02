#pragma once

#include "tasks/auto_aim/armor.hpp"
#include <openvino/openvino.hpp>
#include <opencv2/opencv.hpp>
#include <list>
#include <string>
#include <vector>

namespace auto_aim {

class Yolo26Detector {
public:
    explicit Yolo26Detector(const std::string& model_path,
                            float conf_threshold = 0.25f,
                            float nms_threshold  = 0.45f);

    std::list<Armor> detect(const cv::Mat& bgr_img);

private:
    struct Det {
        int   class_id   = 0;
        float confidence = 0.0f;
        cv::Rect box;
        std::vector<cv::Point2f> keypoints;  // model order: TL, BL, BR, TR
        std::vector<float>       kpt_scores;
    };

    cv::Mat            letterbox(const cv::Mat& src, int tw, int th,
                                 float& scale, int& pad_x, int& pad_y);
    std::vector<float> preprocessToNCHW(const cv::Mat& bgr,
                                        float& scale, int& pad_x, int& pad_y);
    cv::Mat            formatOutputToRows(const cv::Mat& raw);
    std::vector<Det>   postprocess(const cv::Mat& raw_output, const cv::Size& orig_size,
                                   float scale, int pad_x, int pad_y);
    Armor              toArmor(const Det& det);

    static constexpr const char* DEVICE       = "AUTO";
    static constexpr int         INPUT_W      = 640;
    static constexpr int         INPUT_H      = 640;
    static constexpr int         NUM_KEYPOINTS = 4;

    ov::Core          core_;
    ov::CompiledModel compiled_model_;
    ov::InferRequest  infer_request_;

    float conf_threshold_;
    float nms_threshold_;
    bool  first_detect_ = true;
};

}  // namespace auto_aim
