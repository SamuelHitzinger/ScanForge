#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

typedef struct SFRevisitFrameStorage SFRevisitFrameStorage;

/// Immutable sparse frame. Owns at most 500 SIFT descriptors and their pixels /
/// optical camera points; it never retains input image, mask or depth buffers.
@interface SFRevisitFrame : NSObject {
@private
    SFRevisitFrameStorage *_storage;
}
@property(nonatomic, readonly) NSInteger featureCount;
/// Flattened [u0,v0,u1,v1,...] in the supplied rectified RGB grid.
@property(nonatomic, readonly) NSArray<NSNumber *> *pixels;
/// Optical camera [x,y,z] in meters; [0,0,0] for a frame without lifted points.
@property(nonatomic, readonly) NSArray<NSNumber *> *centroid;
- (instancetype)init NS_UNAVAILABLE;
+ (instancetype)new NS_UNAVAILABLE;
@end

@interface SFRevisitMatch : NSObject
/// Row-major 4x4 target camera <- source camera, translation in meters.
@property(nonatomic, readonly) NSArray<NSNumber *> *targetFromSource;
/// Source camera [x,y,z] mean of final inliers, in meters.
@property(nonatomic, readonly) NSArray<NSNumber *> *sourceInlierCentroid;
@property(nonatomic, readonly) NSInteger candidates;
@property(nonatomic, readonly) NSInteger inliers;
@property(nonatomic, readonly) double medianReprojectionPixels;
@property(nonatomic, readonly) double medianDepthMillimeters;
- (instancetype)init NS_UNAVAILABLE;
+ (instancetype)new NS_UNAVAILABLE;
@end

@interface SFRevisitFeatures : NSObject
/// gray/mask: width*height packed UInt8, width bytes per row, nonzero mask = exact
/// object. depth: 320x240 native Float32 meters, 1280 bytes per row, already
/// registered to RGB and object-only; invalid/non-object samples must be NaN.
/// Dimensions must be 8...1280 by 8...960; pixel gates scale from the 640 grid.
/// Intrinsics are 9 row-major numbers for the stated grids. No input is retained.
+ (nullable SFRevisitFrame *)detectGray:(NSData *)gray
                                 mask:(NSData *)mask
                                width:(NSInteger)width
                               height:(NSInteger)height
                                depth:(NSData *)depth
                        rgbIntrinsics:(NSArray<NSNumber *> *)rgbIntrinsics
                      depthIntrinsics:(NSArray<NSNumber *> *)depthIntrinsics
    NS_SWIFT_NAME(detect(gray:mask:width:height:depth:rgbIntrinsics:depthIntrinsics:));

/// Detect on the rectified image; use the returned pixels with the existing
/// lens-aware four-sample depth lift, then call withDepths(_:axialDepths:).
+ (nullable SFRevisitFrame *)detect2DGray:(NSData *)gray
                                   mask:(NSData *)mask
                                  width:(NSInteger)width
                                 height:(NSInteger)height
                          rgbIntrinsics:(NSArray<NSNumber *> *)rgbIntrinsics
    NS_SWIFT_NAME(detect2D(gray:mask:width:height:rgbIntrinsics:));

/// Exactly featureCount native Float32 axial depths, four bytes per element.
/// NaN removes a feature. Caller must enforce object-only four-sample support
/// and a maximum 12mm depth span before supplying each depth. Retains no Data.
+ (nullable SFRevisitFrame *)withDepths:(SFRevisitFrame *)frame
                          axialDepths:(NSData *)axialDepths
    NS_SWIFT_NAME(withDepths(_:axialDepths:));

+ (nullable SFRevisitMatch *)matchSource:(SFRevisitFrame *)source
                                 target:(SFRevisitFrame *)target
    NS_SWIFT_NAME(match(source:target:));
@end

NS_ASSUME_NONNULL_END
