#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <memory>
#include <string>
#include <unordered_map>

// Private interface to src/metal.rs. All pointers borrow the verified checkpoint.
struct Weight {
    const char *name;
    size_t nameLength;
    const uint8_t *bytes;
    size_t length;
};

using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Command = id<MTLCommandBuffer>;
using Encoder = id<MTLComputeCommandEncoder>;
using std::string;

class Decoder {
    id<MTLCommandQueue> queue;
    std::unordered_map<string, size_t> offsets;
    Buffer weights, hidden, projected, attended, delta, memory;
    Pipeline embedding, attention, norm, relu;

    void multiply(Command, Buffer, const string &, Buffer, size_t, size_t, size_t, size_t = 0);
    void attend(Command, size_t, size_t, size_t, size_t, const string &);
    void normalize(Command, size_t, const string &, const string & = "", bool = true);
    void layer(Command, size_t, size_t, size_t, size_t);

public:
    bool load(const Weight *, size_t, const char *, NSError **);
    double run(const int64_t *, size_t, size_t, const float *, size_t, float *);
};

inline MPSMatrix *view(Buffer data, size_t m, size_t n, size_t offset = 0) {
    auto shape = [MPSMatrixDescriptor matrixDescriptorWithRows:m
                                                      columns:n
                                                     rowBytes:n * sizeof(float)
                                                     dataType:MPSDataTypeFloat32];
    return [[MPSMatrix alloc] initWithBuffer:data offset:offset descriptor:shape];
}

inline void dispatch(Encoder enc, size_t items, size_t width = 32) {
    [enc dispatchThreads:MTLSizeMake(items, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    [enc endEncoding];
}
