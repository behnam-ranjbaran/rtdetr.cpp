#pragma once

// ResNet-34vd backbone for RT-DETRv2.

// Only C3/C4/C5 are returned; RT-DETRv2's hybrid encoder does not consume C2.

#include "ggml.h"
#include "common.h" // conv2d_layer, apply_conv2d


#include <vector>


struct resnet_hparams {
    int32_t block_dims[4]   = {  64, 128, 256, 512 }; // C2..C5 channel counts
    int32_t block_counts[4] = {   3,   4,   6,   3 }; // blocks per stage

    int32_t ftype  = 1;      // 0 = f32 weights, 1 = f16 weights
    float   bn_eps = 1e-5f;  // BatchNorm2d default eps, needed for folding
};

struct resnet_outputs {
    struct ggml_tensor * C3; // 128-ch, stride  8
    struct ggml_tensor * C4; // 256-ch, stride 16
    struct ggml_tensor * C5; // 512-ch, stride 32
};

// A vd BasicBlock: two 3x3 conv+BN, plus a projection shortcut on every stage
// head. Official PResNet uses shortcut=false for the first block of every stage,
// including stage 0 where stride/channels do not change.
// conv1 carries the stride and has its ReLU folded in (conv2d_layer::act =
// CONV_ACT_RELU); conv2 is stride 1 and must NOT activate, since the final ReLU
// runs after the residual add.
struct basic_block_layer {
    conv2d_layer conv1;      // in->out,  3x3, stride = block stride, ReLU
    conv2d_layer conv2;      // out->out, 3x3 s1, no activation
    conv2d_layer downsample; // 1x1 projection, no activation; unused unless has_downsample

    bool    has_downsample = false;
    int32_t stride         = 1; // stride of conv1 and of the shortcut avg-pool
};

static ggml_tensor * apply_basic_block(
        ggml_context      * ctx,
        ggml_tensor       * x,
        basic_block_layer & block,
        int64_t             in_channels,
        int64_t             out_channels) {

    const int stride = block.stride;

    // main path: conv1 (3x3, strided, ReLU) -> conv2 (3x3 s1, linear)
    ggml_tensor * cur = apply_conv2d(ctx, x, block.conv1);
    cur = apply_conv2d(ctx, cur, block.conv2);

    // shortcut: official PResNet uses a projection whenever shortcut=false,
    // including the first block of stage 0 (64 -> 64, stride 1).
    ggml_tensor * identity = x;

    if (block.has_downsample) {
        // vd downsample shortcut: avg-pool (kernel = stride) does the spatial
        // downsampling, then a stride-1 1x1 conv + folded BN handles the channel
        // projection. This is the "-D" trick: pooling keeps all activations
        // instead of letting a stride-2 1x1 conv discard 3/4 of them.
        if (stride != 1) {
            identity = ggml_pool_2d(
                ctx,
                x,
                GGML_OP_POOL_AVG,
                stride, // k0
                stride, // k1
                stride, // s0
                stride, // s1
                0.0f,   // p0
                0.0f    // p1
            );
        }

        // 1x1 projection; stride already absorbed by the avg-pool, padding 0.
        identity = apply_conv2d(ctx, identity, block.downsample);
    } else {
        GGML_ASSERT(stride == 1 && in_channels == out_channels);
    }

    cur = ggml_add(ctx, cur, identity);
    cur = ggml_relu(ctx, cur);

    return cur;
}

// One stage = N BasicBlocks. The first block carries the stride and the channel
// change (and thus the downsample shortcut); the rest are identity-shortcut
// blocks at out_channels -> out_channels, stride 1.
struct resnet_stage {
    std::vector<basic_block_layer> blocks;
};

static ggml_tensor * apply_resnet_stage(
        ggml_context * ctx,
        ggml_tensor  * x,
        resnet_stage & stage,
        int64_t        in_channels,
        int64_t        out_channels) {

    ggml_tensor * cur = x;
    for (size_t i = 0; i < stage.blocks.size(); ++i) {
        const int64_t bin = (i == 0) ? in_channels : out_channels;
        cur = apply_basic_block(ctx, cur, stage.blocks[i], bin, out_channels);
    }
    return cur;
}

// The whole backbone: the ResNet-vd three-conv stem + max-pool (stride 4 total),
// then 4 stages. Stage 0 keeps the stride at 4 (C2, not returned); stages 1..3
// each halve resolution, producing C3/C4/C5 at strides 8/16/32. block_dims gives
// the per-stage output channels.
struct resnet_model {
    resnet_hparams hparams;

    // PResNet variant "d" stem:
    //   3x3 s2: 3 -> 32, 3x3 s1: 32 -> 32, 3x3 s1: 32 -> 64
    conv2d_layer stem[3];
    resnet_stage stages[4];
};

inline resnet_outputs apply_resnet(
        ggml_context * ctx,
        ggml_tensor  * x,
        resnet_model & model) {

    const int32_t * dims = model.hparams.block_dims; // {64, 128, 256, 512}

    // vd stem: three 3x3 convs, then 3x3 max-pool s2 -> 64-ch, stride 4
    ggml_tensor * cur = apply_conv2d(ctx, x, model.stem[0]);
    cur = apply_conv2d(ctx, cur, model.stem[1]);
    cur = apply_conv2d(ctx, cur, model.stem[2]);
    cur = ggml_pool_2d(ctx, cur, GGML_OP_POOL_MAX, 3, 3, 2, 2, 1, 1);

    // stage 0: 64 -> 64, stride 1 (C2). first block still projects (stem is also
    // 64-ch here, but the vd reference keeps a downsample on every stage head).
    cur = apply_resnet_stage(ctx, cur, model.stages[0], 64, dims[0]);

    // stage 1: -> C3, 128-ch, stride 8
    cur = apply_resnet_stage(ctx, cur, model.stages[1], dims[0], dims[1]);
    ggml_tensor * c3 = cur;

    // stage 2: -> C4, 256-ch, stride 16
    cur = apply_resnet_stage(ctx, cur, model.stages[2], dims[1], dims[2]);
    ggml_tensor * c4 = cur;

    // stage 3: -> C5, 512-ch, stride 32
    cur = apply_resnet_stage(ctx, cur, model.stages[3], dims[2], dims[3]);
    ggml_tensor * c5 = cur;

    resnet_outputs out;
    out.C3 = c3;
    out.C4 = c4;
    out.C5 = c5;
    return out;
}
