// Replay the exact phone C++ frontend without reference poses or future data.
// Usage: revisit_core_replay PACKED_FOLDER OUTPUT_JSONL [interval_s=.4] [min_age_s=2]
//        revisit_core_replay --self-test
#include "RevisitFeatures.hpp"
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __linux__
#include <sys/resource.h>
#endif

namespace rv = scanforge::revisit;
using Clock = std::chrono::steady_clock;
static double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
static cv::Matx33d intrinsics(const cv::FileNode& node) {
    if (!node.isSeq() || node.size() != 9) throw std::runtime_error("Invalid intrinsics");
    cv::Matx33d k;
    int i = 0;
    for (auto value : node) k.val[i++] = static_cast<double>(value);
    return k;
}
static cv::Point2f project(const cv::Point3f& p, const cv::Matx33d& k) {
    const cv::Vec3d q = k * cv::Vec3d(p.x, p.y, p.z);
    return {static_cast<float>(q[0] / q[2]), static_cast<float>(q[1] / q[2])};
}
static void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}
static int selfTest() {
    rv::Frame a, b;
    a.rgbIntrinsics = b.rgbIntrinsics = cv::Matx33d(467, 0, 320, 0, 467, 240, 0, 0, 1);
    cv::Matx33d rotation;
    cv::Rodrigues(cv::Vec3d(.04, -.13, .08), rotation);
    const cv::Vec3d t(.012, -.007, .004);
    cv::RNG rng(1234);
    for (int i = 0; i < 60; ++i) {
        cv::Point3f p((i % 10 - 4.5f) * .009f, (i / 10 - 2.5f) * .009f,
            .28f + .012f * std::sin(i * .7f));
        cv::Vec3d q = rotation * cv::Vec3d(p.x, p.y, p.z) + t;
        a.points.push_back(p); b.points.emplace_back(q[0], q[1], q[2]);
        a.pixels.push_back(project(p, a.rgbIntrinsics)); b.pixels.push_back(project(b.points.back(), b.rgbIntrinsics));
        cv::Mat descriptor(1, 128, CV_32F);
        rng.fill(descriptor, cv::RNG::UNIFORM, 0, 255);
        a.descriptors.push_back(descriptor); b.descriptors.push_back(descriptor);
    }
    const auto savedRNG = cv::theRNG().state;
    auto fit = rv::match(a, b);
    require(fit.has_value() && fit->inliers == 60, "Known rigid transform rejected");
    require(cv::theRNG().state == savedRNG, "Caller RNG state changed");
    double error = 0;
    for (int row = 0; row < 3; ++row) {
        error += std::abs(fit->targetFromSource(row, 3) - t[row]);
        for (int col = 0; col < 3; ++col) error += std::abs(fit->targetFromSource(row, col) - rotation(row, col));
    }
    require(error < 1e-4, "Wrong transform direction/value");
    auto repeat = rv::match(a, b);
    require(repeat && cv::norm(cv::Mat(fit->targetFromSource), cv::Mat(repeat->targetFromSource)) == 0,
        "Repeated invocation changed output");
    std::vector<float> depths(a.featureCount(), .28f);
    depths[3] = std::numeric_limits<float>::quiet_NaN();
    const auto lifted = rv::withDepths(a, depths);
    require(lifted && lifted->featureCount() == 59 && lifted->points.size() == 59, "Depth filter lost correspondence");
    rv::Frame collinear = a;
    for (int i = 0; i < 60; ++i) {
        collinear.points[i] = cv::Point3f((i - 30) * .002f, 0, .28f);
        collinear.pixels[i] = project(collinear.points[i], collinear.rgbIntrinsics);
    }
    require(!rv::match(collinear, collinear), "Collinear support accepted");
    rv::Frame cluster = a;
    for (int i = 0; i < 60; ++i) {
        cluster.points[i] = cv::Point3f((i % 10) * .0003f, (i / 10) * .0003f, .28f);
        cluster.pixels[i] = project(cluster.points[i], cluster.rgbIntrinsics);
    }
    require(!rv::match(cluster, cluster), "Pixel cluster accepted");
    rv::Frame duplicates = a;
    for (int i = 0; i < 60; ++i) {
        duplicates.points[i] = a.points[i % 6]; duplicates.pixels[i] = a.pixels[i % 6];
    }
    require(!rv::match(duplicates, duplicates), "Duplicate SIFT orientations counted as physical support");
    rv::Frame nonrigid = b;
    for (int i = 0; i < 60; ++i) {
        nonrigid.points[i].x += (i % 3 - 1) * .04f;
        nonrigid.pixels[i] = project(nonrigid.points[i], nonrigid.rgbIntrinsics);
    }
    require(!rv::match(a, nonrigid), "Nonrigid geometry accepted");
    rv::Frame noisy = b;
    for (int i = 0; i < 60; ++i) {
        const float factor = 1 + (i % 2 ? .001f : -.001f) / noisy.points[i].z;
        noisy.points[i] *= factor;
    }
    require(rv::match(a, noisy).has_value(), "Symmetric 1mm axial depth noise rejected");
    rv::Frame halfTurn = a;
    for (int i = 0; i < 60; ++i) {
        halfTurn.points[i].x = -a.points[i].x; halfTurn.points[i].y = -a.points[i].y;
        halfTurn.pixels[i] = project(halfTurn.points[i], halfTurn.rgbIntrinsics);
    }
    require(rv::match(a, halfTurn).has_value(), "Known 180 degree in-plane rigid revisit rejected");
    cv::Mat blank(480, 640, CV_8U, cv::Scalar(0)), full(480, 640, CV_8U, cv::Scalar(255));
    const auto empty = rv::detect2D(blank, full, a.rgbIntrinsics);
    require(empty && empty->featureCount() == 0 && !rv::match(*empty, a), "Blank image did not fail closed");
    cv::Mat noise(480, 640, CV_8U);
    rng.fill(noise, cv::RNG::UNIFORM, 0, 256);
    const auto detected = rv::detect2D(noise, full, a.rgbIntrinsics);
    require(detected && detected->featureCount() <= 500, "Noise image exceeded feature bound");
    rng.fill(noise, cv::RNG::UNIFORM, 0, 256);
    const auto otherNoise = rv::detect2D(noise, full, a.rgbIntrinsics);
    require(static_cast<bool>(otherNoise), "Second noise detection failed");
    const auto firstNoise3D = rv::withDepths(*detected, std::vector<float>(detected->featureCount(), .28f));
    const auto secondNoise3D = rv::withDepths(*otherNoise, std::vector<float>(otherNoise->featureCount(), .28f));
    require(firstNoise3D && secondNoise3D && !rv::match(*firstNoise3D, *secondNoise3D), "Unrelated noise images matched");
    // Exercise the complete detector -> four-sample metric lift -> matcher on
    // real image descriptors, including large image rotation. The image is an
    // exactly planar textured object at known constant axial depth.
    cv::Mat textured(480, 640, CV_8U, cv::Scalar(30)), texture(180, 220, CV_8U);
    rng.fill(texture, cv::RNG::UNIFORM, 0, 256);
    cv::GaussianBlur(texture, texture, cv::Size(3, 3), .7);
    texture.copyTo(textured(cv::Rect(210, 150, 220, 180)));
    cv::Mat objectMask(480, 640, CV_8U, cv::Scalar(0));
    objectMask(cv::Rect(210, 150, 220, 180)).setTo(255);
    cv::Mat axialGrid(240, 320, CV_32F, cv::Scalar(.3f));
    const cv::Matx33d planarK(467, 0, 320, 0, 467, 240, 0, 0, 1);
    const cv::Matx33d planarDepthK(233.5, 0, 160, 0, 233.5, 120, 0, 0, 1);
    const auto texturedSource = rv::detect(textured, objectMask, axialGrid, planarK, planarDepthK);
    require(texturedSource && texturedSource->featureCount() >= 12, "Textured plane had insufficient image features");
    std::vector<int> imageRotationInliers;
    for (double angle : {60.0, 180.0}) {
        const cv::Mat affine = cv::getRotationMatrix2D(cv::Point2f(320, 240), angle, 1);
        cv::Mat rotated, rotatedMask;
        cv::warpAffine(textured, rotated, affine, textured.size());
        cv::warpAffine(objectMask, rotatedMask, affine, objectMask.size(), cv::INTER_NEAREST);
        const auto texturedTarget = rv::detect(rotated, rotatedMask, axialGrid, planarK, planarDepthK);
        require(static_cast<bool>(texturedTarget), "Rotated textured plane detection failed");
        const auto imageFit = rv::match(*texturedSource, *texturedTarget);
        require(imageFit && imageFit->inliers >= 12, "End-to-end rotated image revisit rejected");
        imageRotationInliers.push_back(imageFit->inliers);
        const double radians = angle * CV_PI / 180;
        const cv::Matx33d expected(std::cos(radians), std::sin(radians), 0,
            -std::sin(radians), std::cos(radians), 0, 0, 0, 1);
        double imageError = 0;
        for (int row = 0; row < 3; ++row) {
            imageError += std::abs(imageFit->targetFromSource(row, 3));
            for (int col = 0; col < 3; ++col)
                imageError += std::abs(imageFit->targetFromSource(row, col) - expected(row, col));
        }
        require(imageError < .08, "End-to-end rotated image returned wrong rigid transform");
    }
    auto badK = a.rgbIntrinsics; badK(0, 0) = std::numeric_limits<double>::quiet_NaN();
    require(!rv::detect2D(blank, full, badK), "Nonfinite intrinsics accepted");
    std::cout << "{\"self_test\":\"passed\",\"rigid_inliers\":" << fit->inliers
        << ",\"transform_absolute_error_sum\":" << error
        << ",\"image_rotation_60_inliers\":" << imageRotationInliers[0]
        << ",\"image_rotation_180_inliers\":" << imageRotationInliers[1] << "}\n";
    return 0;
}

struct Key { int id; double time; std::shared_ptr<const rv::Frame> frame; };
int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--self-test") return selfTest();
        if (argc < 3) throw std::runtime_error("Usage: revisit_core_replay PACKED_FOLDER OUTPUT_JSONL [interval=.4] [min_age=2]");
        const std::string folder = argv[1];
        const double interval = argc > 3 ? std::stod(argv[3]) : .4;
        const double minimumAge = argc > 4 ? std::stod(argv[4]) : 2;
        require(interval > 0 && minimumAge >= 0, "Invalid interval/age");
        cv::FileStorage input(folder + "/frames.json", cv::FileStorage::READ);
        require(input.isOpened(), "Could not open frames.json");
        const auto k = intrinsics(input["K_rgb"]);
        const int width = static_cast<int>(input["size"][0]), height = static_cast<int>(input["size"][1]);
        require(width >= 8 && height >= 8 && width <= 1280 && height <= 960, "Unsupported input dimensions");
        std::ifstream sensor(folder + "/sensor.bin", std::ios::binary);
        std::ofstream output(argv[2]);
        std::ofstream keysOutput(std::string(argv[2]) + ".keys.jsonl");
        require(sensor.is_open() && output.is_open() && keysOutput.is_open(), "Could not open sensor or output");
        output.precision(17);
        keysOutput.precision(17);
        std::vector<Key> bank;
        bank.reserve(160);
        std::vector<std::uint8_t> gray(width * height), mask(gray.size());
        std::vector<float> depth(320 * 240);
        double last = -std::numeric_limits<double>::infinity(), detectionMS = 0, matchingMS = 0;
        int frames = 0, comparisons = 0, links = 0, maximumCount = 0, totalCount = 0;
        const auto start = Clock::now();
        for (auto row : input["frames"]) {
            const double time = static_cast<double>(row["time"]);
            if (row["depth_size"].empty() || time - last < interval - 1e-9) continue;
            last = time;
            require(static_cast<int>(row["depth_size"][0]) == 320 && static_cast<int>(row["depth_size"][1]) == 240,
                "Unsupported depth dimensions");
            const auto offset = static_cast<std::streamoff>(static_cast<double>(row["offset"]));
            sensor.seekg(offset);
            sensor.read(reinterpret_cast<char *>(gray.data()), gray.size());
            sensor.read(reinterpret_cast<char *>(mask.data()), mask.size());
            sensor.read(reinterpret_cast<char *>(depth.data()), depth.size() * sizeof(float));
            require(sensor.good(), "Truncated sensor frame");
            const auto detectStart = Clock::now();
            const auto frame = rv::detect(cv::Mat(height, width, CV_8U, gray.data()), cv::Mat(height, width, CV_8U, mask.data()),
                cv::Mat(240, 320, CV_32F, depth.data()), k, intrinsics(row["K_depth"]));
            detectionMS += milliseconds(detectStart);
            require(static_cast<bool>(frame), "Frontend failed on valid packed frame");
            ++frames;
            maximumCount = std::max(maximumCount, static_cast<int>(frame->featureCount()));
            totalCount += static_cast<int>(frame->featureCount());
            std::optional<rv::MatchResult> best;
            const Key *anchor = nullptr;
            const auto matchStart = Clock::now();
            for (const auto& old : bank) {
                if (time - old.time < minimumAge || old.frame->featureCount() < 12 || frame->featureCount() < 12) continue;
                ++comparisons;
                const auto fit = rv::match(*old.frame, *frame);
                if (fit && (!best || fit->inliers > best->inliers
                    || (fit->inliers == best->inliers && fit->medianReprojectionPixels < best->medianReprojectionPixels))) {
                    best = fit; anchor = &old;
                }
            }
            matchingMS += milliseconds(matchStart);
            const int id = static_cast<int>(row["id"]);
            std::ostringstream matchRow;
            matchRow.precision(17);
            if (best) {
                ++links;
                matchRow << "{\"a\":" << anchor->id << ",\"b\":" << id << ",\"dt_s\":" << time - anchor->time
                    << ",\"inliers\":" << best->inliers << ",\"candidates\":" << best->candidates
                    << ",\"median_px\":" << best->medianReprojectionPixels
                    << ",\"median_depth_mm\":" << best->medianDepthMillimeters << ",\"source_centroid\":[";
                for (int i = 0; i < 3; ++i) matchRow << (i ? "," : "") << best->sourceInlierCentroid[i];
                matchRow << "],\"T_BA\":[";
                for (int r = 0; r < 4; ++r) {
                    matchRow << (r ? ",[" : "[");
                    for (int c = 0; c < 4; ++c) matchRow << (c ? "," : "") << best->targetFromSource(r, c);
                    matchRow << "]";
                }
                matchRow << "]}";
                output << matchRow.str() << '\n';
            }
            // Preserve early anchors throughout the complete scan. Never keep
            // raw images or references, and never insert future frames.
            if (bank.size() < 160 && frame->featureCount() >= 12
                && frame->centroid[2] >= .1 && frame->centroid[2] <= static_cast<double>(.6f)) {
                bank.push_back({id, time, frame});
                keysOutput << "{\"id\":" << id << ",\"time\":" << time << ",\"feature_count\":" << frame->featureCount()
                    << ",\"centroid\":[" << frame->centroid[0] << ',' << frame->centroid[1] << ',' << frame->centroid[2]
                    << "],\"match\":" << (best ? matchRow.str() : "null") << "}\n";
            }
        }
        long peakKB = 0;
#ifdef __linux__
        rusage usage{}; getrusage(RUSAGE_SELF, &usage); peakKB = usage.ru_maxrss;
#endif
        std::cout << "{\"frames\":" << frames << ",\"bank\":" << bank.size() << ",\"links\":" << links
            << ",\"comparisons\":" << comparisons << ",\"mean_features\":" << (frames ? double(totalCount) / frames : 0)
            << ",\"max_features\":" << maximumCount << ",\"detect_ms\":" << detectionMS
            << ",\"match_ms\":" << matchingMS << ",\"wall_ms\":" << milliseconds(start)
            << ",\"peak_rss_kb\":" << peakKB << "}\n";
        return 0;
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
