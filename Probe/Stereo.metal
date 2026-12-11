// SF Probe: synthetic data generation and the PatchMatch-style stereo inner loop.
//
// One "evaluation" = one (pixel, plane hypothesis, source image) triple: the plane's
// homography maps an 11 x 11 reference window (sampled at step 2 = 36 taps, or step 1 =
// 121 taps) into the source; the source is sampled bilinearly; the cost is 1 - weighted NCC
// with COLMAP-style bilateral weights from the reference (colour and distance).
#include <metal_stdlib>
using namespace metal;

struct GenParams {
    uint width;
    uint height;
    float maskA;   // ellipse semi-axes in pixels
    float maskB;
};

struct StereoParams {
    uint width;
    uint height;
    uint hypotheses;   // H: hypotheses per pixel per dispatch
    uint iteration;    // changes the hypotheses between dispatches
    int radius;        // window radius (5 -> 11 x 11)
    int step;          // 2 -> 36 taps, 1 -> 121 taps
    uint numSources;
    float sigmaSpatial;
    float sigmaColor;
    float depthMin;
    float depthMax;
    float fx;
    float fy;
    float cx;
    float cy;
    uint originY;      // first image row of this dispatch (the work is cut into bands of rows)
};

// Per source: plane-induced homography H = A + b * m^T with A = K R K^-1, b = K t and
// m = K^-T n / dist for the plane n . X = dist in the reference camera frame.
struct SourceCam {
    float3x3 A;
    float3 b;
};

inline uint pcg(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

inline float unitHash(uint v) { return float(pcg(v)) * (1.0 / 4294967296.0); }

inline float latticeHash(int2 c, uint salt) {
    return unitHash(uint(c.x) * 73856093u ^ uint(c.y) * 19349663u ^ (salt * 83492791u));
}

inline float valueNoise(float2 p, uint salt) {
    float2 i = floor(p);
    float2 f = p - i;
    float2 u = f * f * (3.0 - 2.0 * f);
    int2 c = int2(i);
    float a = latticeHash(c, salt);
    float b = latticeHash(c + int2(1, 0), salt);
    float d = latticeHash(c + int2(0, 1), salt);
    float e = latticeHash(c + int2(1, 1), salt);
    return mix(mix(a, b, u.x), mix(d, e, u.x), u.y);
}

// Smooth noise with detail at 96, 48, 24, 12, 6 and 3 px, contrast stretched to ~0..1.
inline float scene(float2 p) {
    float v = 0.0, amp = 0.5, total = 0.0, scale = 1.0 / 96.0;
    for (uint o = 0; o < 6; o++) {
        v += amp * valueNoise(p * scale, o + 1u);
        total += amp;
        amp *= 0.6;
        scale *= 2.0;
    }
    return saturate((v / total - 0.5) * 2.2 + 0.5);
}

// z = 0: reference image, mask, cost init; z = 1...5: source images (the reference scene seen
// through each source's homography at mid depth, plus a little independent noise).
kernel void gen_images(texture2d<float, access::write> ref [[texture(0)]],
                       texture2d_array<float, access::write> src [[texture(1)]],
                       texture2d<float, access::write> mask [[texture(2)]],
                       texture2d<float, access::write> cost [[texture(3)]],
                       constant GenParams& G [[buffer(0)]],
                       constant float3x3* srcToRef [[buffer(1)]],
                       uint3 gid [[thread_position_in_grid]])
{
    if (gid.x >= G.width || gid.y >= G.height) return;
    float2 p = float2(gid.xy);
    if (gid.z == 0) {
        ref.write(float4(scene(p)), gid.xy);
        float2 d = (p - 0.5 * float2(G.width - 1, G.height - 1)) / float2(G.maskA, G.maskB);
        mask.write(float4(dot(d, d) <= 1.0 ? 1.0 : 0.0), gid.xy);
        cost.write(float4(2.0), gid.xy);
    } else {
        uint s = gid.z - 1;
        float3 q = srcToRef[s] * float3(p, 1.0);
        float v = scene(q.xy / q.z) + 0.04 * (unitHash(gid.x * 9781u ^ gid.y * 6271u ^ s * 1013u) - 0.5);
        src.write(float4(saturate(v)), gid.xy, s);
    }
}

kernel void stereo_eval(texture2d<float, access::read> ref [[texture(0)]],
                        texture2d_array<float, access::sample> src [[texture(1)]],
                        texture2d<float, access::read> mask [[texture(2)]],
                        texture2d<float, access::read_write> cost [[texture(3)]],
                        texture2d<half, access::write> hyp [[texture(4)]],
                        constant StereoParams& P [[buffer(0)]],
                        constant SourceCam* cams [[buffer(1)]],
                        uint2 tid [[thread_position_in_grid]])
{
    const uint2 gid = uint2(tid.x, tid.y + P.originY);   // the dispatch covers one band of rows
    if (gid.x >= P.width || gid.y >= P.height) return;
    if (mask.read(gid).r < 0.5) return;   // only pixels on the object do work

    constexpr sampler bil(coord::normalized, address::clamp_to_edge, filter::linear);
    const float2 invSize = 1.0 / float2(P.width, P.height);
    const int2 maxPix = int2(P.width - 1, P.height - 1);
    const float invS = 1.0 / (2.0 * P.sigmaSpatial * P.sigmaSpatial);
    const float invC = 1.0 / (2.0 * P.sigmaColor * P.sigmaColor);
    const float x = float(gid.x), y = float(gid.y);
    const float rc = ref.read(gid).r;
    const float3 ray = float3((x - P.cx) / P.fx, (y - P.cy) / P.fy, 1.0);

    float bestCost = cost.read(gid).r;
    half4 bestHyp = half4(0.0h);
    bool improved = false;
    uint pixSeed = pcg(gid.x + gid.y * P.width);

    for (uint h = 0; h < P.hypotheses; h++) {
        uint seed = pcg(pixSeed ^ pcg(P.iteration * 64u + h));
        float depth = mix(P.depthMin, P.depthMax, unitHash(seed));
        float3 n = normalize(float3(unitHash(seed + 1u) - 0.5, unitHash(seed + 2u) - 0.5, -1.0));
        float dist = dot(n, ray * depth);
        float3 m = float3(n.x / P.fx, n.y / P.fy, n.z - n.x * P.cx / P.fx - n.y * P.cy / P.fy) / dist;

        float costSum = 0.0;
        for (uint s = 0; s < P.numSources; s++) {
            float3 b = cams[s].b;
            float3x3 Hm = cams[s].A + float3x3(b * m.x, b * m.y, b * m.z);
            float3 base = Hm * float3(x, y, 1.0);
            float sw = 0.0, sr = 0.0, ss = 0.0, srr = 0.0, sss = 0.0, srs = 0.0;
            for (int dy = -P.radius; dy <= P.radius; dy += P.step) {
                for (int dx = -P.radius; dx <= P.radius; dx += P.step) {
                    int2 rp = clamp(int2(gid) + int2(dx, dy), int2(0), maxPix);
                    float r = ref.read(uint2(rp)).r;
                    float dr = r - rc;
                    float w = exp(-float(dx * dx + dy * dy) * invS - dr * dr * invC);
                    float3 q = base + Hm[0] * float(dx) + Hm[1] * float(dy);
                    float2 uv = (q.xy / q.z + 0.5) * invSize;
                    float v = src.sample(bil, uv, s).r;
                    sw += w;
                    sr += w * r;
                    ss += w * v;
                    srr += w * r * r;
                    sss += w * v * v;
                    srs += w * r * v;
                }
            }
            float inv = 1.0 / sw;
            float mr = sr * inv, ms = ss * inv;
            float vr = srr * inv - mr * mr;
            float vs = sss * inv - ms * ms;
            float cv = srs * inv - mr * ms;
            float ncc = (vr > 1e-6 && vs > 1e-6) ? cv * rsqrt(vr * vs) : 0.0;
            costSum += 1.0 - clamp(ncc, -1.0, 1.0);
        }
        float c = costSum / float(P.numSources);
        if (c < bestCost) {
            bestCost = c;
            bestHyp = half4(half(depth), half(n.x), half(n.y), half(n.z));
            improved = true;
        }
    }
    if (improved) {
        cost.write(float4(bestCost), gid);
        hyp.write(bestHyp, gid);
    }
}

// Reference point: pure bilinear sampling at the same window pattern, all pixels, all
// sources, no weights and no correlation.
kernel void sample_only(texture2d_array<float, access::sample> src [[texture(0)]],
                        texture2d<float, access::write> outTex [[texture(1)]],
                        constant StereoParams& P [[buffer(0)]],
                        constant SourceCam* cams [[buffer(1)]],
                        uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= P.width || gid.y >= P.height) return;
    constexpr sampler bil(coord::normalized, address::clamp_to_edge, filter::linear);
    const float2 invSize = 1.0 / float2(P.width, P.height);
    float acc = 0.0;
    for (uint s = 0; s < P.numSources; s++) {
        float3x3 Hm = cams[s].A;
        float3 base = Hm * float3(float(gid.x), float(gid.y), 1.0);
        for (int dy = -P.radius; dy <= P.radius; dy += P.step) {
            for (int dx = -P.radius; dx <= P.radius; dx += P.step) {
                float3 q = base + Hm[0] * float(dx) + Hm[1] * float(dy);
                acc += src.sample(bil, (q.xy / q.z + 0.5) * invSize, s).r;
            }
        }
    }
    outTex.write(float4(acc), gid);
}
