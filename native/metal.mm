#import "metal.h"

// Pack only decoder weights. The Rust side provides bounded, verified slices.
bool Decoder::load(const Weight *table, size_t count, const char *source, NSError **error) {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device || !MPSSupportsMTLDevice(device)) return false;
    queue = [device newCommandQueue];
    auto library = [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                         options:nil error:error];
    if (!library) return false;
    auto pipeline = [&](NSString *name) {
        auto function = [library newFunctionWithName:name];
        return [device newComputePipelineStateWithFunction:function error:error];
    };
    embedding = pipeline(@"embed");
    attention = pipeline(@"attention");
    norm = pipeline(@"normalize_row");
    relu = pipeline(@"activate");
    if (!queue || !embedding || !attention || !norm || !relu ||
        norm.threadExecutionWidth != 32 || attention.threadExecutionWidth != 32) return false;

    size_t total = 0;
    for (size_t i = 0; i < count; ++i) total += table[i].length;
    weights = [device newBufferWithLength:total options:MTLResourceStorageModeShared];
    if (!weights) return false;
    size_t cursor = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto &entry = table[i];
        offsets.emplace(string(entry.name, entry.nameLength), cursor);
        memcpy(static_cast<uint8_t *>(weights.contents) + cursor, entry.bytes, entry.length);
        cursor += entry.length;
    }
    auto scratch = [&](size_t width) {
        return [device newBufferWithLength:2000 * width * sizeof(float)
                                   options:MTLResourceStorageModePrivate];
    };
    hidden = scratch(768);
    projected = scratch(2304);
    attended = scratch(768);
    delta = scratch(768);
    return hidden && projected && attended && delta;
}

extern "C" Decoder *t2m_metal_load(const Weight *table, size_t count, const char *source,
                                   char *message, size_t capacity) {
    @autoreleasepool {
        try {
            NSError *error = nil;
            auto decoder = std::make_unique<Decoder>();
            if (decoder->load(table, count, source, &error)) return decoder.release();
            const char *reason = error ? error.localizedDescription.UTF8String
                                       : "No compatible Metal device or insufficient memory";
            snprintf(message, capacity, "%s", reason);
        } catch (const std::exception &error) {
            snprintf(message, capacity, "%s", error.what());
        }
        return nullptr;
    }
}

extern "C" void t2m_metal_release(Decoder *decoder) {
    delete decoder;
}

extern "C" double t2m_metal_run(Decoder *decoder, const int64_t *ids, size_t rows, size_t length,
                                 const float *memory, size_t words, float *scores) {
    @autoreleasepool {
        try {
            return decoder->run(ids, rows, length, memory, words, scores);
        } catch (const std::exception &) {
            return -1;
        }
    }
}
