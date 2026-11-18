#include "RevisitFeatures.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>

namespace scanforge::revisit {
namespace {
constexpr int minimumInliers = 12;
constexpr double maximumPixelError = 1.5;
constexpr double maximumMetricError = 0.015;
constexpr double minimumSecondAxisMeters = 0.004;
constexpr double minimumSecondAxisPixels = 4.0;

bool validSize(int width, int height) {
    return width >= 8 && height >= 8 && width <= 1280 && height <= 960;
}
double pixelScale(const Frame& frame) { return static_cast<double>(frame.width) / imageWidth; }

// This module is the app's only OpenCV client. Configure its global pool once,
// before feature work: a utility job must not fan out across capture cores.
void configureWorker() {
    static std::once_flag once;
    std::call_once(once, [] { cv::setNumThreads(1); });
}

// OpenCV's RNG is thread-local. Preserve the caller's random stream.
struct ScopedRNG {
    std::uint64_t previous = cv::theRNG().state;
    ScopedRNG() { cv::theRNG().state = 0x5346524556495349ULL; }
    ~ScopedRNG() { cv::theRNG().state = previous; }
};

bool validIntrinsics(const cv::Matx33d& k) {
    for (double x : k.val) if (!std::isfinite(x)) return false;
    return k(0, 0) > 0 && k(1, 1) > 0 && std::abs(k(2, 0)) < 1e-10
        && std::abs(k(2, 1)) < 1e-10 && std::abs(k(2, 2) - 1) < 1e-10
        && std::abs(cv::determinant(k)) > 1e-12;
}

bool finite(const cv::Vec3d& p) {
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
}

cv::Vec3d vector(const cv::Point3f& p) { return {p.x, p.y, p.z}; }

bool lift(const cv::Point2f& pixel, const cv::Mat& depth,
    const cv::Matx33d& inverseRGB, const cv::Matx33d& depthK, cv::Point3f& out) {
    cv::Vec3d ray = inverseRGB * cv::Vec3d(pixel.x, pixel.y, 1);
    if (!finite(ray) || ray[2] <= 0) return false;
    ray /= ray[2];
    const cv::Vec3d projected = depthK * ray;
    const double u = projected[0] / projected[2], v = projected[1] / projected[2];
    if (!std::isfinite(u) || !std::isfinite(v) || u < 0 || v < 0
        || u >= depth.cols - 1 || v >= depth.rows - 1) return false;
    const int x = static_cast<int>(u), y = static_cast<int>(v);
    const double z[] = {depth.at<float>(y, x), depth.at<float>(y, x + 1),
        depth.at<float>(y + 1, x), depth.at<float>(y + 1, x + 1)};
    for (double sample : z) if (!std::isfinite(sample) || sample < static_cast<double>(0.1f)
        || sample > static_cast<double>(0.6f)) return false;
    const auto range = std::minmax_element(std::begin(z), std::end(z));
    if (*range.second - *range.first > 0.012) return false;
    const double dx = u - x, dy = v - y;
    const double inverseZ = (1-dx)*(1-dy)/z[0] + dx*(1-dy)/z[1]
        + (1-dx)*dy/z[2] + dx*dy/z[3];
    const cv::Vec3d p = ray / inverseZ;
    if (!finite(p)) return false;
    out = cv::Point3f(static_cast<float>(p[0]), static_cast<float>(p[1]), static_cast<float>(p[2]));
    return true;
}

bool validFrame(const Frame& f) {
    const auto n = f.points.size();
    if (n < minimumInliers || n > maximumFeatures || f.pixels.size() != n
        || f.descriptors.type() != CV_32FC1 || f.descriptors.rows != static_cast<int>(n)
        || f.descriptors.cols != 128 || !validSize(f.width, f.height) || !validIntrinsics(f.rgbIntrinsics)
        || !cv::checkRange(f.descriptors)) return false;
    for (std::size_t i = 0; i < n; ++i) {
        if (!finite(vector(f.points[i])) || f.points[i].z <= 0
            || !std::isfinite(f.pixels[i].x) || !std::isfinite(f.pixels[i].y)) return false;
    }
    return true;
}

double median(std::vector<double> values) {
    const auto middle = values.begin() + values.size() / 2;
    std::nth_element(values.begin(), middle, values.end());
    const double upper = *middle;
    return values.size() % 2 ? upper : (upper + *std::max_element(values.begin(), middle)) * 0.5;
}

// The second principal standard deviation rejects collinear/clustered support;
// it permits planar object faces, unlike a minimum third singular value.
bool support(const Frame& f, const std::vector<cv::DMatch>& pairs,
    const std::vector<int>& selected, bool source) {
    cv::Mat points(static_cast<int>(selected.size()), 3, CV_64F);
    cv::Mat pixels(static_cast<int>(selected.size()), 2, CV_64F);
    for (int row = 0; row < points.rows; ++row) {
        const auto& pair = pairs[selected[row]];
        const int i = source ? pair.queryIdx : pair.trainIdx;
        const auto& p = f.points[i]; const auto& xy = f.pixels[i];
        points.at<double>(row, 0) = p.x; points.at<double>(row, 1) = p.y; points.at<double>(row, 2) = p.z;
        pixels.at<double>(row, 0) = xy.x; pixels.at<double>(row, 1) = xy.y;
    }
    const cv::PCA spatial(points, cv::Mat(), cv::PCA::DATA_AS_ROW);
    const cv::PCA image(pixels, cv::Mat(), cv::PCA::DATA_AS_ROW);
    return spatial.eigenvalues.at<double>(1) >= minimumSecondAxisMeters * minimumSecondAxisMeters
        && image.eigenvalues.at<double>(1) >= std::pow(minimumSecondAxisPixels * pixelScale(f), 2);
}

double reprojection(const cv::Vec3d& point, const cv::Matx33d& k, const cv::Point2f& pixel) {
    if (!finite(point) || point[2] <= 0) return std::numeric_limits<double>::infinity();
    const cv::Vec3d projected = k * point;
    return std::hypot(projected[0] / projected[2] - pixel.x, projected[1] / projected[2] - pixel.y);
}
} // namespace

std::shared_ptr<const Frame> detect(const cv::Mat& gray, const cv::Mat& exactMask,
    const cv::Mat& depth, const cv::Matx33d& rgbK, const cv::Matx33d& depthK) noexcept {
    try {
        ScopedRNG rng;
        if (gray.type() != CV_8UC1 || exactMask.type() != CV_8UC1 || depth.type() != CV_32FC1
            || !validSize(gray.cols, gray.rows) || exactMask.size() != gray.size()
            || depth.cols != depthWidth || depth.rows != depthHeight
            || !validIntrinsics(rgbK) || !validIntrinsics(depthK)) return nullptr;
        const auto detected = detect2D(gray, exactMask, rgbK);
        if (!detected) return nullptr;
        auto frame = std::make_shared<Frame>();
        frame->width = gray.cols; frame->height = gray.rows;
        frame->rgbIntrinsics = rgbK;
        frame->pixels.reserve(maximumFeatures); frame->points.reserve(maximumFeatures);
        const cv::Matx33d inverseRGB = rgbK.inv();
        for (int i = 0; i < static_cast<int>(detected->pixels.size()); ++i) {
            cv::Point3f point;
            if (!lift(detected->pixels[i], depth, inverseRGB, depthK, point)) continue;
            frame->pixels.push_back(detected->pixels[i]); frame->points.push_back(point);
            frame->descriptors.push_back(detected->descriptors.row(i));
            frame->centroid += vector(point);
        }
        // Release push_back's spare descriptor capacity before banking frames.
        if (!frame->descriptors.empty()) frame->descriptors = frame->descriptors.clone();
        if (!frame->points.empty()) frame->centroid /= static_cast<double>(frame->points.size());
        return frame;
    } catch (...) { return nullptr; }
}

std::shared_ptr<const Frame> detect2D(const cv::Mat& gray, const cv::Mat& exactMask,
    const cv::Matx33d& rgbK) noexcept {
    try {
        configureWorker();
        ScopedRNG rng;
        if (gray.type() != CV_8UC1 || exactMask.type() != CV_8UC1
            || !validSize(gray.cols, gray.rows) || exactMask.size() != gray.size()
            || !validIntrinsics(rgbK)) return nullptr;
        cv::Mat eroded;
        const int erosionSize = 2 * std::max(1, static_cast<int>(std::lround(3.0 * gray.cols / imageWidth))) + 1;
        cv::erode(exactMask, eroded, cv::Mat::ones(erosionSize, erosionSize, CV_8U), cv::Point(-1, -1), 1,
            cv::BORDER_CONSTANT, cv::Scalar(0));
        auto frame = std::make_shared<Frame>();
        frame->width = gray.cols; frame->height = gray.rows;
        frame->rgbIntrinsics = rgbK;
        const cv::Rect bounds = cv::boundingRect(eroded);
        if (bounds.empty()) return frame;
        // Keep contextual texture around every object component, while avoiding
        // a full-resolution background scale pyramid. A 16px-aligned origin
        // preserves the image phase through the useful small-object octaves.
        const int margin = static_cast<int>(std::ceil(64.0 * gray.cols / imageWidth));
        const int left = std::max(0, bounds.x - margin) / 16 * 16;
        const int top = std::max(0, bounds.y - margin) / 16 * 16;
        const int right = std::min(gray.cols, (bounds.x + bounds.width + margin + 15) / 16 * 16);
        const int bottom = std::min(gray.rows, (bounds.y + bounds.height + margin + 15) / 16 * 16);
        const cv::Rect region(left, top, right - left, bottom - top);
        auto sift = cv::SIFT::create(0, 3, .004, 12, 1.6);
        std::vector<cv::KeyPoint> keypoints;
        // OpenCV applies its global nfeatures limit before the supplied mask.
        // Detect without that limit, then cap the object-only keypoints before
        // descriptor computation so background texture cannot consume the bank.
        sift->detect(gray(region), keypoints, eroded(region));
        std::stable_sort(keypoints.begin(), keypoints.end(), [](const auto& a, const auto& b) {
            if (a.response != b.response) return a.response > b.response;
            if (a.pt.y != b.pt.y) return a.pt.y < b.pt.y;
            if (a.pt.x != b.pt.x) return a.pt.x < b.pt.x;
            if (a.size != b.size) return a.size < b.size;
            return a.angle < b.angle;
        });
        if (keypoints.size() > maximumFeatures) keypoints.resize(maximumFeatures);
        if (!keypoints.empty()) sift->compute(gray(region), keypoints, frame->descriptors);
        frame->pixels.reserve(keypoints.size());
        for (const auto& keypoint : keypoints) frame->pixels.push_back(keypoint.pt + cv::Point2f(left, top));
        return frame;
    } catch (...) { return nullptr; }
}

std::shared_ptr<const Frame> withDepths(const Frame& input, const std::vector<float>& depths) noexcept {
    try {
        ScopedRNG rng;
        const auto n = input.pixels.size();
        if (n > maximumFeatures || depths.size() != n || !validSize(input.width, input.height) || !validIntrinsics(input.rgbIntrinsics)
            || (n && (input.descriptors.type() != CV_32FC1
                || input.descriptors.rows != static_cast<int>(n) || input.descriptors.cols != 128
                || !cv::checkRange(input.descriptors)))) return nullptr;
        auto frame = std::make_shared<Frame>();
        frame->width = input.width; frame->height = input.height;
        frame->rgbIntrinsics = input.rgbIntrinsics;
        const auto inverse = input.rgbIntrinsics.inv();
        for (std::size_t i = 0; i < n; ++i) {
            const double depth = depths[i];
            if (!std::isfinite(depth) || depth < static_cast<double>(0.1f)
                || depth > static_cast<double>(0.6f)) continue;
            cv::Vec3d ray = inverse * cv::Vec3d(input.pixels[i].x, input.pixels[i].y, 1);
            if (!finite(ray) || ray[2] <= 0) continue;
            const cv::Vec3d p = ray * (depth / ray[2]);
            frame->pixels.push_back(input.pixels[i]);
            frame->points.emplace_back(static_cast<float>(p[0]), static_cast<float>(p[1]), static_cast<float>(p[2]));
            frame->descriptors.push_back(input.descriptors.row(static_cast<int>(i)));
            frame->centroid += p;
        }
        if (!frame->descriptors.empty()) frame->descriptors = frame->descriptors.clone();
        if (!frame->points.empty()) frame->centroid /= static_cast<double>(frame->points.size());
        return frame;
    } catch (...) { return nullptr; }
}

std::optional<MatchResult> match(const Frame& source, const Frame& target) noexcept {
    try {
        configureWorker();
        ScopedRNG rng;
        if (!validFrame(source) || !validFrame(target)) return std::nullopt;
        cv::BFMatcher matcher(cv::NORM_L2);
        std::vector<std::vector<cv::DMatch>> nearest;
        std::vector<cv::DMatch> reverse;
        // Keep the probe's current -> old ratio direction, then express pairs
        // as source -> target for PnP and support calculations.
        matcher.knnMatch(target.descriptors, source.descriptors, nearest, 2);
        matcher.match(source.descriptors, target.descriptors, reverse);
        std::vector<int> reverseTarget(source.featureCount(), -1);
        for (const auto& m : reverse) reverseTarget[m.queryIdx] = m.trainIdx;
        std::vector<cv::DMatch> pairs;
        for (const auto& two : nearest) {
            if (two.size() != 2) continue;
            const auto& a = two[0];
            if (a.distance < .75f * two[1].distance && reverseTarget[a.trainIdx] == a.queryIdx)
                pairs.emplace_back(a.trainIdx, a.queryIdx, a.distance);
        }
        // SIFT may emit several orientations at the same physical pixel. They
        // must not count as independent geometric support. Keep the strongest
        // descriptor agreement with >=1px spacing in both images.
        std::stable_sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
            if (a.distance != b.distance) return a.distance < b.distance;
            if (a.queryIdx != b.queryIdx) return a.queryIdx < b.queryIdx;
            return a.trainIdx < b.trainIdx;
        });
        std::vector<cv::DMatch> independent;
        for (const auto& pair : pairs) {
            bool duplicate = false;
            for (const auto& kept : independent) {
                if (cv::norm(source.pixels[pair.queryIdx] - source.pixels[kept.queryIdx]) < pixelScale(source)
                    || cv::norm(target.pixels[pair.trainIdx] - target.pixels[kept.trainIdx]) < pixelScale(target)) {
                    duplicate = true; break;
                }
            }
            if (!duplicate) independent.push_back(pair);
        }
        pairs = std::move(independent);
        if (pairs.size() < minimumInliers) return std::nullopt;
        std::vector<cv::Point3f> a;
        std::vector<cv::Point2f> b;
        for (const auto& pair : pairs) { a.push_back(source.points[pair.queryIdx]); b.push_back(target.pixels[pair.trainIdx]); }
        cv::Mat rotationVector, translation, ransacInliers;
        if (!cv::solvePnPRansac(a, b, target.rgbIntrinsics,
            cv::noArray(), rotationVector, translation, false, 300, maximumPixelError * pixelScale(target), .999,
            ransacInliers, cv::SOLVEPNP_EPNP) || ransacInliers.total() < minimumInliers) return std::nullopt;
        cv::Matx33d rotation;
        cv::Vec3d t;
        std::vector<cv::Point3f> refineA;
        std::vector<cv::Point2f> refineB;
        for (int row = 0; row < static_cast<int>(ransacInliers.total()); ++row) {
            const int i = ransacInliers.at<int>(row);
            refineA.push_back(a[i]); refineB.push_back(b[i]);
        }
        if (refineA.size() < minimumInliers || refineA.size() * 2 < pairs.size()) return std::nullopt;
        // EPNP's planar all-inlier refit may have a poor metric initialization
        // despite correct pixel support. Refine those pixel inliers first;
        // all measured-depth checks below use the final refined pose.
        if (!cv::solvePnP(refineA, refineB, target.rgbIntrinsics, cv::noArray(), rotationVector,
            translation, true, cv::SOLVEPNP_ITERATIVE)) return std::nullopt;
        cv::Rodrigues(rotationVector, rotation);
        t = cv::Vec3d(translation.at<double>(0), translation.at<double>(1), translation.at<double>(2));
        if (!finite(t)) return std::nullopt;
        for (double x : rotation.val) if (!std::isfinite(x)) return std::nullopt;
        std::vector<int> selected;
        std::vector<double> pixels, metric;
        cv::Vec3d centroid(0, 0, 0);
        // Recompute every criterion after refinement; never return stale RANSAC
        // support. The inverse of this same pose supplies backward validation.
        for (int i = 0; i < static_cast<int>(pairs.size()); ++i) {
            const auto& pair = pairs[i];
            const cv::Vec3d src = vector(source.points[pair.queryIdx]), dst = vector(target.points[pair.trainIdx]);
            const cv::Vec3d fit = rotation * src + t;
            const double depthError = cv::norm(fit - dst);
            const double forward = reprojection(fit, target.rgbIntrinsics, target.pixels[pair.trainIdx]);
            const double backward = reprojection(rotation.t() * (dst - t), source.rgbIntrinsics, source.pixels[pair.queryIdx]);
            if (!std::isfinite(depthError) || !std::isfinite(forward) || !std::isfinite(backward) || depthError > maximumMetricError
                || forward > maximumPixelError * pixelScale(target)
                || backward > maximumPixelError * pixelScale(source)) continue;
            selected.push_back(i); pixels.push_back(forward); metric.push_back(depthError * 1000); centroid += src;
        }
        if (selected.size() < minimumInliers || selected.size() * 2 < pairs.size()
            || !support(source, pairs, selected, true) || !support(target, pairs, selected, false)) return std::nullopt;
        MatchResult result;
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col) result.targetFromSource(row, col) = rotation(row, col);
            result.targetFromSource(row, 3) = t[row];
        }
        result.sourceInlierCentroid = centroid / static_cast<double>(selected.size());
        result.candidates = static_cast<int>(pairs.size()); result.inliers = static_cast<int>(selected.size());
        result.medianReprojectionPixels = median(std::move(pixels));
        result.medianDepthMillimeters = median(std::move(metric));
        return result;
    } catch (...) { return std::nullopt; }
}
} // namespace scanforge::revisit
