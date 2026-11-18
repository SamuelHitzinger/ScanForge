#import "SFRevisitFeatures.h"
#include "RevisitFeatures.hpp"
#include <cmath>
#include <cstring>

namespace revisit = scanforge::revisit;

struct SFRevisitFrameStorage {
    std::shared_ptr<const revisit::Frame> frame;
};

@interface SFRevisitFrame ()
- (instancetype)initWithFrame:(std::shared_ptr<const revisit::Frame>)frame;
- (const revisit::Frame *)cppFrame;
@end

@interface SFRevisitMatch ()
- (instancetype)initWithResult:(const revisit::MatchResult &)result;
@end

static NSArray<NSNumber *> *SFVector(const cv::Vec3d& v) {
    return @[@(v[0]), @(v[1]), @(v[2])];
}

static bool SFIntrinsics(NSArray<NSNumber *> *values, cv::Matx33d& k) {
    if (values.count != 9) return false;
    for (NSUInteger i = 0; i < 9; ++i) {
        id value = values[i];
        if (![value isKindOfClass:[NSNumber class]]) return false;
        k.val[i] = [value doubleValue];
        if (!std::isfinite(k.val[i])) return false;
    }
    return true;
}

@implementation SFRevisitFrame
- (instancetype)initWithFrame:(std::shared_ptr<const revisit::Frame>)frame {
    self = [super init];
    if (self) _storage = new SFRevisitFrameStorage{std::move(frame)};
    return self;
}
- (void)dealloc { delete _storage; }
- (const revisit::Frame *)cppFrame { return _storage ? _storage->frame.get() : nullptr; }
- (NSInteger)featureCount { return _storage ? static_cast<NSInteger>(_storage->frame->featureCount()) : 0; }
- (NSArray<NSNumber *> *)pixels {
    NSMutableArray<NSNumber *> *values = [NSMutableArray arrayWithCapacity:self.featureCount * 2];
    if (_storage) for (const auto& pixel : _storage->frame->pixels) {
        [values addObject:@(pixel.x)]; [values addObject:@(pixel.y)];
    }
    return [values copy];
}
- (NSArray<NSNumber *> *)centroid { return SFVector(_storage ? _storage->frame->centroid : cv::Vec3d(0, 0, 0)); }
@end

@implementation SFRevisitMatch
- (instancetype)initWithResult:(const revisit::MatchResult &)result {
    self = [super init];
    if (self) {
        NSMutableArray<NSNumber *> *transform = [NSMutableArray arrayWithCapacity:16];
        for (double value : result.targetFromSource.val) [transform addObject:@(value)];
        _targetFromSource = [transform copy];
        _sourceInlierCentroid = SFVector(result.sourceInlierCentroid);
        _candidates = result.candidates;
        _inliers = result.inliers;
        _medianReprojectionPixels = result.medianReprojectionPixels;
        _medianDepthMillimeters = result.medianDepthMillimeters;
    }
    return self;
}
@end

@implementation SFRevisitFeatures
+ (SFRevisitFrame *)detectGray:(NSData *)gray mask:(NSData *)mask width:(NSInteger)width height:(NSInteger)height depth:(NSData *)depth
    rgbIntrinsics:(NSArray<NSNumber *> *)rgbIntrinsics depthIntrinsics:(NSArray<NSNumber *> *)depthIntrinsics {
    try {
        cv::Matx33d rgbK, depthK;
        if (width < 8 || height < 8 || width > 1280 || height > 960
            || gray.length != static_cast<NSUInteger>(width * height) || mask.length != gray.length
            || depth.length != revisit::depthWidth * revisit::depthHeight * sizeof(float)
            || !SFIntrinsics(rgbIntrinsics, rgbK) || !SFIntrinsics(depthIntrinsics, depthK)) return nil;
        // NSData does not promise float alignment. Copy only this transient
        // depth grid to aligned storage; the sparse result retains none of it.
        std::vector<float> depths(revisit::depthWidth * revisit::depthHeight);
        std::memcpy(depths.data(), depth.bytes, depth.length);
        const cv::Mat image(static_cast<int>(height), static_cast<int>(width), CV_8UC1, const_cast<void *>(gray.bytes));
        const cv::Mat object(static_cast<int>(height), static_cast<int>(width), CV_8UC1, const_cast<void *>(mask.bytes));
        const cv::Mat z(revisit::depthHeight, revisit::depthWidth, CV_32FC1, depths.data());
        auto frame = revisit::detect(image, object, z, rgbK, depthK);
        return frame ? [[SFRevisitFrame alloc] initWithFrame:std::move(frame)] : nil;
    } catch (...) { return nil; }
}

+ (SFRevisitFrame *)detect2DGray:(NSData *)gray mask:(NSData *)mask width:(NSInteger)width height:(NSInteger)height
    rgbIntrinsics:(NSArray<NSNumber *> *)rgbIntrinsics {
    try {
        cv::Matx33d rgbK;
        if (width < 8 || height < 8 || width > 1280 || height > 960
            || gray.length != static_cast<NSUInteger>(width * height) || mask.length != gray.length
            || !SFIntrinsics(rgbIntrinsics, rgbK)) return nil;
        const cv::Mat image(static_cast<int>(height), static_cast<int>(width), CV_8UC1, const_cast<void *>(gray.bytes));
        const cv::Mat object(static_cast<int>(height), static_cast<int>(width), CV_8UC1, const_cast<void *>(mask.bytes));
        auto frame = revisit::detect2D(image, object, rgbK);
        return frame ? [[SFRevisitFrame alloc] initWithFrame:std::move(frame)] : nil;
    } catch (...) { return nil; }
}

+ (SFRevisitFrame *)withDepths:(SFRevisitFrame *)input axialDepths:(NSData *)axialDepths {
    try {
        const auto *source = [input cppFrame];
        if (!source || axialDepths.length != source->featureCount() * sizeof(float)) return nil;
        std::vector<float> depths(source->featureCount());
        if (!depths.empty()) std::memcpy(depths.data(), axialDepths.bytes, axialDepths.length);
        auto frame = revisit::withDepths(*source, depths);
        return frame ? [[SFRevisitFrame alloc] initWithFrame:std::move(frame)] : nil;
    } catch (...) { return nil; }
}

+ (SFRevisitMatch *)matchSource:(SFRevisitFrame *)source target:(SFRevisitFrame *)target {
    try {
        const auto *a = [source cppFrame], *b = [target cppFrame];
        if (!a || !b) return nil;
        const auto result = revisit::match(*a, *b);
        return result ? [[SFRevisitMatch alloc] initWithResult:*result] : nil;
    } catch (...) { return nil; }
}
@end
