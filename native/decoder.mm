#import "metal.h"

// Matrix products, attention, and residuals share one command buffer per prefix.
void Decoder::multiply(Command command, Buffer x, const string &name, Buffer out,
                       size_t m, size_t k, size_t n, size_t offset) {
    auto product = [[MPSMatrixMultiplication alloc] initWithDevice:queue.device
                                                     transposeLeft:NO transposeRight:YES
                                                        resultRows:m resultColumns:n
                                                   interiorColumns:k alpha:1.0 beta:0.0];
    [product encodeToCommandBuffer:command
                        leftMatrix:view(x, m, k, offset)
                       rightMatrix:view(weights, n, k, offsets.at(name))
                      resultMatrix:view(out, m, n)];
}

void Decoder::attend(Command command, size_t rows, size_t span, size_t words, size_t index,
                     const string &prefix) {
    Encoder enc = [command computeCommandEncoder];
    uint32_t sizes[] = {uint32_t(span), uint32_t(words)};
    [enc setComputePipelineState:attention];
    [enc setBuffer:projected offset:0 atIndex:0];
    [enc setBuffer:(words ? memory : projected) offset:index * words * 1536 * sizeof(float) atIndex:1];
    [enc setBuffer:weights offset:offsets.at(prefix + "multihead_attn.in_proj_bias") atIndex:2];
    [enc setBuffer:attended offset:0 atIndex:3];
    [enc setBytes:sizes length:sizeof(sizes) atIndex:4];
    dispatch(enc, rows * 8 * 32);
}

void Decoder::normalize(Command command, size_t rows, const string &name,
                        const string &bias, bool residual) {
    Encoder enc = [command computeCommandEncoder];
    uint32_t flags = (residual ? 1 : 0) | (bias.empty() ? 0 : 2);
    [enc setComputePipelineState:norm];
    [enc setBuffer:hidden offset:0 atIndex:0];
    [enc setBuffer:delta offset:0 atIndex:1];
    [enc setBuffer:weights offset:(bias.empty() ? 0 : offsets.at(bias)) atIndex:2];
    [enc setBuffer:weights offset:offsets.at(name + ".weight") atIndex:3];
    [enc setBuffer:weights offset:offsets.at(name + ".bias") atIndex:4];
    [enc setBytes:&flags length:sizeof(flags) atIndex:5];
    dispatch(enc, rows * 32);
}

void Decoder::layer(Command command, size_t rows, size_t span, size_t words, size_t i) {
    string name = "decoder.layers." + std::to_string(i) + ".";
    multiply(command, hidden, name + "self_attn.to_qkv.weight", projected, rows, 768, 2304);
    attend(command, rows, span, 0, i, name);
    multiply(command, attended, name + "self_attn.to_out.weight", delta, rows, 768, 768);
    normalize(command, rows, name + "norm1");

    multiply(command, hidden, name + "multihead_attn.in_proj_weight", projected, rows, 768, 768);
    attend(command, rows, span, words, i, name);
    multiply(command, attended, name + "multihead_attn.out_proj.weight", delta, rows, 768, 768);
    normalize(command, rows, name + "norm2", name + "multihead_attn.out_proj.bias");

    multiply(command, hidden, name + "linear1.weight", projected, rows, 768, 1024);
    Encoder enc = [command computeCommandEncoder];
    [enc setComputePipelineState:relu];
    [enc setBuffer:projected offset:0 atIndex:0];
    [enc setBuffer:weights offset:offsets.at(name + "linear1.bias") atIndex:1];
    dispatch(enc, rows * 1024, 256);
    multiply(command, projected, name + "linear2.weight", delta, rows, 1024, 768);
    normalize(command, rows, name + "norm3", name + "linear2.bias");
}

double Decoder::run(const int64_t *ids, size_t n, size_t span, const float *kv,
                    size_t words, float *scores) {
    auto device = queue.device;
    auto input = [device newBufferWithBytes:ids length:n * sizeof(int64_t)
                                    options:MTLResourceStorageModeShared];
    auto result = [device newBufferWithLength:524 * sizeof(float) options:MTLResourceStorageModeShared];
    const size_t bytes = 18 * words * 1536 * sizeof(float);
    if (span == 1 || memory.length != bytes) {
        memory = [device newBufferWithBytes:kv length:bytes
                                    options:MTLResourceStorageModeShared];
    }
    Command command = [queue commandBuffer];
    if (!input || !result || !command || !memory) return -1;
    Encoder enc = [command computeCommandEncoder];
    [enc setComputePipelineState:embedding];
    [enc setBuffer:input offset:0 atIndex:0];
    [enc setBuffer:weights offset:offsets.at("input_emb.weight") atIndex:1];
    [enc setBuffer:weights offset:offsets.at("pos_encoder.pe") atIndex:2];
    [enc setBuffer:hidden offset:0 atIndex:3];
    dispatch(enc, n * 768, 256);
    for (size_t i = 0; i < 18; ++i) layer(command, n, span, words, i);
    normalize(command, n, "decoder.norm", "", false);
    multiply(command, hidden, "projection.weight", result, 1, 768, 524, (n - 1) * 768 * sizeof(float));
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) return -1;
    auto bias = static_cast<const float *>(weights.contents) + offsets.at("projection.bias") / sizeof(float);
    auto values = static_cast<const float *>(result.contents);
    for (size_t i = 0; i < 524; ++i) scores[i] = values[i] + bias[i];
    return command.GPUEndTime - command.GPUStartTime;
}
