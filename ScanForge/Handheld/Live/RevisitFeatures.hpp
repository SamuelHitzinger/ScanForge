#pragma once

// Foundation-free frontend shared by the phone bridge and offline replay.
#include <opencv2/core.hpp>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace scanforge::revisit {

inline constexpr int imageWidth = 640;
inline constexpr int imageHeight = 480;
inline constexpr int depthWidth = 320;
inline constexpr int depthHeight = 240;
inline constexpr int maximumFeatures = 500;

// No image or depth storage survives detection. Descriptors are owned CV_32F
// SIFT rows (128 floats each), bounded to maximumFeatures even on tied responses.
struct Frame {
    int width = imageWidth;
    int height = imageHeight;
    cv::Matx33d rgbIntrinsics;
    std::vector<cv::Point2f> pixels;
    std::vector<cv::Point3f> points;
    cv::Mat descriptors;
    cv::Vec3d centroid{0, 0, 0};
    std::size_t featureCount() const noexcept { return pixels.size(); }
};

struct MatchResult {
    // Target optical camera <- source optical camera; translation is meters.
    cv::Matx44d targetFromSource = cv::Matx44d::eye();
    cv::Vec3d sourceInlierCentroid{0, 0, 0};
    int candidates = 0;
    int inliers = 0;
    double medianReprojectionPixels = 0;
    double medianDepthMillimeters = 0;
};

// Up to 1280x960 CV_8UC1 gray/exact object mask and 320x240 CV_32FC1
// registered axial depth in meters. Nonzero mask means object. The matrices
// may have padded rows. Intrinsics refer to these grids in optical coordinates.
// Depth must already exclude non-object samples (NaN is recommended).
// Invalid inputs/OpenCV failures fail closed. Valid frames may have zero features.
std::shared_ptr<const Frame> detect(const cv::Mat& gray, const cv::Mat& exactMask,
    const cv::Mat& depth, const cv::Matx33d& rgbIntrinsics,
    const cv::Matx33d& depthIntrinsics) noexcept;

// For the phone's lens-aware depth sampler: detect on the rectified RGB grid,
// sample axial depth externally at each returned pixel, then filter and lift.
std::shared_ptr<const Frame> detect2D(const cv::Mat& gray, const cv::Mat& exactMask,
    const cv::Matx33d& rgbIntrinsics) noexcept;
std::shared_ptr<const Frame> withDepths(const Frame& frame,
    const std::vector<float>& axialDepths) noexcept;

// Mutual nearest L2 + 0.75 ratio, metric PnP, iterative refinement and final
// bidirectional pixel/3D checks. No poses, image bank or reference inputs.
std::optional<MatchResult> match(const Frame& source, const Frame& target) noexcept;

} // namespace scanforge::revisit
