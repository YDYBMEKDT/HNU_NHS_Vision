#include "yolo26_detector.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>

namespace auto_aim {

// ─── Construction ────────────────────────────────────────────────────────────

Yolo26Detector::Yolo26Detector(const std::string& model_path,
                                float conf_threshold,
                                float nms_threshold)
    : conf_threshold_(conf_threshold), nms_threshold_(nms_threshold)
{
    auto model      = core_.read_model(model_path);
    compiled_model_ = core_.compile_model(model, DEVICE);
    infer_request_  = compiled_model_.create_infer_request();
}

// ─── Public detect() ─────────────────────────────────────────────────────────

std::list<Armor> Yolo26Detector::detect(const cv::Mat& bgr_img)
{
    float scale = 1.0f;
    int   pad_x = 0, pad_y = 0;

    std::vector<float> blob = preprocessToNCHW(bgr_img, scale, pad_x, pad_y);

    ov::Tensor input_tensor(
        ov::element::f32,
        ov::Shape{1, 3, static_cast<size_t>(INPUT_H), static_cast<size_t>(INPUT_W)},
        blob.data());
    infer_request_.set_input_tensor(input_tensor);
    infer_request_.infer();

    auto out_tensor = infer_request_.get_output_tensor();
    auto out_shape  = out_tensor.get_shape();

    if (first_detect_) {
        std::cout << "[Yolo26] output shape: [";
        for (size_t i = 0; i < out_shape.size(); ++i) {
            std::cout << out_shape[i];
            if (i + 1 < out_shape.size()) std::cout << ", ";
        }
        std::cout << "]" << std::endl;
    }

    std::vector<int> cv_shape;
    for (auto d : out_shape) cv_shape.push_back(static_cast<int>(d));
    cv::Mat raw(static_cast<int>(cv_shape.size()), cv_shape.data(),
                CV_32F, out_tensor.data<float>());
    cv::Mat output = raw.clone();

    auto dets = postprocess(output, bgr_img.size(), scale, pad_x, pad_y);
    first_detect_ = false;

    std::list<Armor> result;
    for (const auto& d : dets)
        result.push_back(toArmor(d));
    return result;
}

// ─── Preprocessing ───────────────────────────────────────────────────────────

cv::Mat Yolo26Detector::letterbox(const cv::Mat& src, int tw, int th,
                                   float& scale, int& pad_x, int& pad_y)
{
    scale = std::min(tw / static_cast<float>(src.cols),
                     th / static_cast<float>(src.rows));
    int nw = static_cast<int>(std::round(src.cols * scale));
    int nh = static_cast<int>(std::round(src.rows * scale));
    pad_x  = (tw - nw) / 2;
    pad_y  = (th - nh) / 2;

    cv::Mat resized;
    cv::resize(src, resized, cv::Size(nw, nh));
    cv::Mat out(th, tw, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(out(cv::Rect(pad_x, pad_y, nw, nh)));
    return out;
}

std::vector<float> Yolo26Detector::preprocessToNCHW(const cv::Mat& bgr,
                                                      float& scale, int& pad_x, int& pad_y)
{
    cv::Mat lb = letterbox(bgr, INPUT_W, INPUT_H, scale, pad_x, pad_y);
    cv::Mat rgb;
    cv::cvtColor(lb, rgb, cv::COLOR_BGR2RGB);
    cv::Mat rgbf;
    rgb.convertTo(rgbf, CV_32FC3, 1.0 / 255.0);

    std::vector<cv::Mat> ch;
    cv::split(rgbf, ch);

    std::vector<float> blob(3 * INPUT_H * INPUT_W);
    int plane = INPUT_H * INPUT_W;
    for (int c = 0; c < 3; ++c)
        std::memcpy(blob.data() + c * plane, ch[c].ptr<float>(), plane * sizeof(float));
    return blob;
}

// ─── Output reshaping ────────────────────────────────────────────────────────

cv::Mat Yolo26Detector::formatOutputToRows(const cv::Mat& raw)
{
    if (raw.empty()) return {};
    cv::Mat pred;
    if (raw.dims == 3) {
        int d1 = raw.size[1], d2 = raw.size[2];
        cv::Mat tmp(d1, d2, CV_32F, const_cast<float*>(raw.ptr<float>()));
        // [1, 18, 300] -> [300, 18]
        if (d1 <= 128 && d2 > d1) cv::transpose(tmp, pred);
        else                       pred = tmp;
    } else if (raw.dims == 2) {
        int d0 = raw.size[0], d1 = raw.size[1];
        cv::Mat tmp(d0, d1, CV_32F, const_cast<float*>(raw.ptr<float>()));
        if (d0 <= 128 && d1 > d0) cv::transpose(tmp, pred);
        else                       pred = tmp;
    } else {
        return {};
    }
    return pred;
}

// ─── Postprocess ─────────────────────────────────────────────────────────────

static inline float clampF(float v, float lo, float hi)
{
    return std::max(lo, std::min(v, hi));
}

std::vector<Yolo26Detector::Det> Yolo26Detector::postprocess(
    const cv::Mat& raw_output, const cv::Size& orig_size,
    float scale, int pad_x, int pad_y)
{
    cv::Mat pred = formatOutputToRows(raw_output);
    if (pred.empty()) return {};

    int rows = pred.rows, cols = pred.cols;

    if (first_detect_)
        std::cout << "[Yolo26] pred rows=" << rows << " cols=" << cols << std::endl;

    // Supported layouts:
    //   18 = x1y1x2y2(4) + score(1) + cls_id(1) + 4*3kpts  (post-NMS, [1,300,18])
    //   52 = xywh(4) + 36cls + 4*3kpts
    //   53 = xywh(4) + obj(1) + 36cls + 4*3kpts
    //   17 = xywh(4) + score(1) + 4*3kpts  (single-class)
    int mode = -1;
    if      (cols == 18) mode = 18;
    else if (cols == 52) mode = 52;
    else if (cols == 53) mode = 53;
    else if (cols == 17) mode = 17;
    else {
        std::cerr << "[Yolo26] unsupported output cols=" << cols << std::endl;
        return {};
    }

    std::vector<cv::Rect>              boxes;
    std::vector<float>                 confs;
    std::vector<int>                   cids;
    std::vector<std::vector<cv::Point2f>> all_kpts;
    std::vector<std::vector<float>>       all_ks;

    float max_score = 0.0f;

    for (int i = 0; i < rows; ++i) {
        const float* d = pred.ptr<float>(i);
        float conf = 0.0f;
        int   cid  = 0;
        int   kpt_start = 0;

        if (mode == 18) {
            conf = d[4];
            cid  = static_cast<int>(std::round(d[5]));
            kpt_start = 6;
        } else if (mode == 52) {
            int best = 0; float bs = 0.0f;
            for (int c = 0; c < 36; ++c)
                if (d[4 + c] > bs) { bs = d[4 + c]; best = c; }
            conf = bs; cid = best; kpt_start = 40;
        } else if (mode == 53) {
            float obj = d[4];
            int best = 0; float bs = 0.0f;
            for (int c = 0; c < 36; ++c)
                if (d[5 + c] > bs) { bs = d[5 + c]; best = c; }
            conf = obj * bs; cid = best; kpt_start = 41;
        } else {  // 17
            conf = d[4]; cid = 0; kpt_start = 5;
        }

        if (conf > max_score) max_score = conf;
        if (conf < conf_threshold_) continue;

        float a0 = d[0], a1 = d[1], a2 = d[2], a3 = d[3];
        if (a0 <= 2.0f && a1 <= 2.0f && a2 <= 2.0f && a3 <= 2.0f) {
            a0 *= INPUT_W; a1 *= INPUT_H; a2 *= INPUT_W; a3 *= INPUT_H;
        }
        float x1, y1, x2, y2;
        bool is_xyxy = (mode == 18) ||
                       (a2 > a0 && a3 > a1 &&
                        a0 >= -10.f && a1 >= -10.f &&
                        a2 <= INPUT_W + 20.f && a3 <= INPUT_H + 20.f);
        if (is_xyxy) { x1 = a0; y1 = a1; x2 = a2; y2 = a3; }
        else         { x1 = a0 - a2/2; y1 = a1 - a3/2; x2 = a0 + a2/2; y2 = a1 + a3/2; }

        int left   = std::max(0, std::min((int)((x1 - pad_x) / scale), orig_size.width  - 1));
        int top    = std::max(0, std::min((int)((y1 - pad_y) / scale), orig_size.height - 1));
        int right  = std::max(0, std::min((int)((x2 - pad_x) / scale), orig_size.width  - 1));
        int bottom = std::max(0, std::min((int)((y2 - pad_y) / scale), orig_size.height - 1));
        int bw = right - left, bh = bottom - top;
        if (bw <= 1 || bh <= 1) continue;

        std::vector<cv::Point2f> kpts;
        std::vector<float>       ks;
        for (int k = 0; k < NUM_KEYPOINTS; ++k) {
            float kx = d[kpt_start + k * 3 + 0];
            float ky = d[kpt_start + k * 3 + 1];
            float kc = d[kpt_start + k * 3 + 2];
            if (kx <= 2.0f && ky <= 2.0f) { kx *= INPUT_W; ky *= INPUT_H; }
            float ox = clampF((kx - pad_x) / scale, 0.f, (float)(orig_size.width  - 1));
            float oy = clampF((ky - pad_y) / scale, 0.f, (float)(orig_size.height - 1));
            kpts.emplace_back(ox, oy);
            ks.push_back(kc);
        }

        boxes.push_back(cv::Rect(left, top, bw, bh));
        confs.push_back(conf);
        cids.push_back(cid);
        all_kpts.push_back(kpts);
        all_ks.push_back(ks);
    }

    if (first_detect_)
        std::cout << "[Yolo26] max_score=" << max_score
                  << " candidates=" << boxes.size() << std::endl;

    // mode 18 is already post-NMS
    std::vector<int> indices;
    if (mode == 18) {
        indices.resize(boxes.size());
        std::iota(indices.begin(), indices.end(), 0);
    } else {
        cv::dnn::NMSBoxes(boxes, confs, conf_threshold_, nms_threshold_, indices);
    }

    std::vector<Det> result;
    for (int idx : indices) {
        Det det;
        det.class_id   = cids[idx];
        det.confidence = confs[idx];
        det.box        = boxes[idx];
        det.keypoints  = all_kpts[idx];
        det.kpt_scores = all_ks[idx];
        result.push_back(det);
    }
    return result;
}

// ─── Convert to Armor ────────────────────────────────────────────────────────

Armor Yolo26Detector::toArmor(const Det& det)
{
    // YOLO26 keypoint order: kp[0]=TL, kp[1]=BL, kp[2]=BR, kp[3]=TR
    // Solver expects:        pts[0]=TL, pts[1]=TR, pts[2]=BR, pts[3]=BL
    std::vector<cv::Point2f> pts = {
        det.keypoints[0],  // TL
        det.keypoints[3],  // TR
        det.keypoints[2],  // BR
        det.keypoints[1]   // BL
    };

    // YOLO26 36-class layout:
    //   group = class_id / 9  -> 0=Blue, 1=Red, 2=Neutral, 3=Purple
    //   label = class_id % 9  -> 0=G(sentry), 1=1, 2=2, 3=3, 4=4, 5=5, 6=O(outpost), 7=Bs, 8=Bb
    Armor armor(det.class_id, det.confidence, det.box, pts);
    armor.duplicated = false;

    int color_group = det.class_id / 9;
    int label       = det.class_id % 9;

    switch (color_group) {
        case 0:  armor.color = blue;       break;
        case 1:  armor.color = red;        break;
        case 2:  armor.color = extinguish; break;
        case 3:  armor.color = purple;     break;
        default: armor.color = extinguish; break;
    }

    switch (label) {
        case 0:  armor.name = sentry;    break;
        case 1:  armor.name = one;       break;
        case 2:  armor.name = two;       break;
        case 3:  armor.name = three;     break;
        case 4:  armor.name = four;      break;
        case 5:  armor.name = five;      break;
        case 6:  armor.name = outpost;   break;
        case 7:  armor.name = base;      break;
        case 8:  armor.name = base;      break;
        default: armor.name = not_armor; break;
    }

    // label==1(hero) and label==7/8(base) are big; everything else small
    armor.type = (label == 1 || label == 7 || label == 8) ? big : small;

    armor.class_id   = det.class_id;
    armor.confidence = det.confidence;

    return armor;
}

}  // namespace auto_aim
