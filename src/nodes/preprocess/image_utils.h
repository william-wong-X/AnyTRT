#pragma once

#include <vector>

#include <opencv2/core.hpp>

namespace anytrt
{

inline void resizeAndNormalize(
    const cv::Mat& src,
    cv::Mat& dst,
    int target_h,
    int target_w,
    const std::vector<float>& mean,
    const std::vector<float>& std,
    bool letterbox)
{
    if (letterbox)
    {
        float scale = std::min(
            static_cast<float>(target_w) / src.cols,
            static_cast<float>(target_h) / src.rows);
        int new_w = static_cast<int>(src.cols * scale);
        int new_h = static_cast<int>(src.rows * scale);

        cv::Mat resized;
        cv::resize(src, resized, cv::Size(new_w, new_h));

        dst = cv::Mat::zeros(target_h, target_w, CV_32FC3);
        int pad_top = (target_h - new_h) / 2;
        int pad_left = (target_w - new_w) / 2;

        cv::Mat roi = dst(cv::Rect(pad_left, pad_top, new_w, new_h));
        resized.convertTo(roi, CV_32FC3);
    }
    else
    {
        cv::resize(src, dst, cv::Size(target_w, target_h));
        dst.convertTo(dst, CV_32FC3, 1.0 / 255.0);
    }
}

inline void normalizeAndHWC2CHW(
    cv::Mat& img,
    std::vector<float>& output,
    const std::vector<float>& mean,
    const std::vector<float>& std)
{
    int h = img.rows;
    int w = img.cols;
    int c = img.channels();
    output.resize(c * h * w);

    for (int ch = 0; ch < c; ++ch)
    {
        for (int row = 0; row < h; ++row)
        {
            for (int col = 0; col < w; ++col)
            {
                float val = img.at<cv::Vec3f>(row, col)[ch];
                val = (val - mean[ch]) / std[ch];
                output[ch * h * w + row * w + col] = val;
            }
        }
    }
}

} // namespace anytrt
