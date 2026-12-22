#include <metal_stdlib>
using namespace metal;

// The reference adds the first positional row to the entire prefix.
kernel void embed(device const long *ids, device const float *tokens,
                  device const float *position, device float *x,
                  uint index [[thread_position_in_grid]]) {
    uint column = index % 768;
    x[index] = tokens[uint(ids[index / 768]) * 768 + column] * sqrt(768.f) + position[column];
}

kernel void activate(device float *x, device const float *bias,
                     uint index [[thread_position_in_grid]]) {
    x[index] = max(x[index] + bias[index % 1024], 0.f);
}

// One SIMD group per 768-wide row. A final normalization has no residual.
kernel void normalize_row(device float *x, device const float *delta,
                          device const float *bias, device const float *weight,
                          device const float *shift, constant uint &flags,
                          uint row [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    float elements[24];
    float sum = 0;
    for (uint j = 0; j < 24; ++j) {
        uint column = j * 32 + lane;
        uint index = row * 768 + column;
        float value = x[index];
        if (flags & 1) value += delta[index] + ((flags & 2) ? bias[column] : 0.f);
        elements[j] = value;
        sum += value;
    }
    float mean = simd_sum(sum) / 768.f;
    float squares = 0;
    for (uint j = 0; j < 24; ++j) {
        elements[j] -= mean;
        squares += elements[j] * elements[j];
    }
    float scale = rsqrt(simd_sum(squares) / 768.f + 1e-5f);
    for (uint j = 0; j < 24; ++j) {
        uint column = j * 32 + lane;
        x[row * 768 + column] = elements[j] * scale * weight[column] + shift[column];
    }
}

inline float3 channels(device const float *x, uint i) {
    return float3(x[i], x[i + 32], x[i + 64]);
}

// A SIMD group owns a 96-wide head. Streaming softmax avoids an L × L matrix.
// Self-attention views the three projections as [8,L,96] without a transpose.
// Cross-attention uses [L,8,96] and the caption's precomputed keys and values.
kernel void attention(device const float *q, device const float *kv, device const float *bias,
                      device float *out, constant uint2 &sizes,
                      uint row [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    bool cross = sizes.y != 0;
    uint head = cross ? row % 8 : row / sizes.x;
    uint limit = cross ? sizes.y : row % sizes.x + 1;
    uint dst = row * 96 + lane;
    uint src = cross ? dst : (row / 8) * 2304 + (row % 8) * 96 + lane;
    float3 query = channels(q, src);
    if (cross) query += channels(bias, head * 96 + lane);
    float3 sum = 0;
    float maximum = -INFINITY, denominator = 0;
    for (uint j = 0; j < limit; ++j) {
        uint key = head * sizes.x + j;
        uint offset = cross ? j * 1536 + head * 96 + lane
                            : (key / 8) * 2304 + (key % 8) * 96 + 768 + lane;
        float score = simd_sum(dot(query, channels(kv, offset))) * rsqrt(96.f);
        float highest = max(maximum, score);
        float prior = exp(maximum - highest);
        float next = exp(score - highest);
        denominator = denominator * prior + next;
        sum = sum * prior + next * channels(kv, offset + 768);
        maximum = highest;
    }
    sum /= denominator;
    out[dst] = sum.x;
    out[dst + 32] = sum.y;
    out[dst + 64] = sum.z;
}
