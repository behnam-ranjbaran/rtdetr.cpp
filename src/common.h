#pragma once

// Shared neural-network building blocks for RT-DETRv2.
//
// One unified Conv2d (+ optional BatchNorm2d + optional activation) layer used
// everywhere: the ResNet-vd backbone (ReLU), the hybrid encoder's CCFM neck
// (SiLU), and the per-scale 1x1 projections (no activation). Keeping a single
// struct + apply function means the GGUF loader has exactly one conv binder and
// the call sites read the same way across files.

#include "ggml.h"
#include "ggml_extend.hpp" // Winograd F(2x2,3x3) conv

enum conv_activation {
    CONV_ACT_NONE = 0, // linear
    CONV_ACT_RELU,
    CONV_ACT_SILU,
};

// Conv2d (+ optional BatchNorm2d + optional activation), inference only.
//
// Weight layout is ggml's [KW, KH, Cin, Cout]. BN params are the PyTorch
// state_dict tensors (1D [Cout]); they are reshaped to [1,1,Cout,1] at apply
// time so they broadcast over the [W,H,C,B] feature map. eps is added to the
// variance at apply time, so the loaded weights need no mutation.
//
// When batch_norm is true the conv has no bias and BN supplies the offset:
//   y = (x - mean) / sqrt(var + eps) * gamma + beta
// When batch_norm is false, `bias` (if non-null) is added instead.
struct conv2d_layer {
    struct ggml_tensor * weight = nullptr; // [KW, KH, Cin, Cout]
    struct ggml_tensor * bias   = nullptr; // [Cout], optional (used only when !batch_norm)

    // BatchNorm2d params (1D [Cout]); ignored unless batch_norm == true.
    struct ggml_tensor * bn_weight = nullptr; // gamma
    struct ggml_tensor * bn_bias   = nullptr; // beta
    struct ggml_tensor * bn_mean   = nullptr; // running_mean
    struct ggml_tensor * bn_var    = nullptr; // running_var

    int   stride     = 1;
    int   padding    = 1;
    bool  batch_norm = true;
    conv_activation act = CONV_ACT_NONE;
    float bn_eps     = 1e-5f; // BatchNorm2d default eps 
};

static inline ggml_tensor * apply_conv2d(
        ggml_context       * ctx,
        ggml_tensor        * x,
        const conv2d_layer & layer) {
    // 3x3 stride-1 convs (the bulk of the ResNet backbone + RepVGG neck) run via
    // Winograd F(2x2,3x3) -- ~2.25x fewer multiplies than im2col/GEMM. Other
    // shapes (1x1, strided, 7x7 stem) fall back to direct conv inside this call.
    ggml_tensor * y = ggml_ext::ggml_conv_2d_winograd(
        ctx, layer.weight, x, layer.stride, layer.padding);

    const int64_t C = layer.weight->ne[3]; // Cout

    if (layer.batch_norm) {
        // BN is a per-channel affine map. Its scale/shift are precomputed at
        // load time (precompute_bn_affine): bn_weight now holds
        //   scale = gamma / sqrt(var + eps)
        // and bn_bias now holds
        //   shift = beta - mean * scale
        // so inference is just  y = y * scale + shift  -- two passes over the
        // [W,H,C,B] feature map, no sqrt/div at runtime. BN stays a separate
        // layer (not folded into the conv weights). bn_mean/bn_var are unused
        // at inference. Both reshape to [1,1,C,1] to broadcast over the map.
        ggml_tensor * scale = ggml_reshape_4d(ctx, layer.bn_weight, 1, 1, C, 1);
        ggml_tensor * shift = ggml_reshape_4d(ctx, layer.bn_bias,   1, 1, C, 1);

        y = ggml_mul(ctx, y, scale);
        y = ggml_add(ctx, y, shift);
    } else if (layer.bias) {
        y = ggml_add(ctx, y, ggml_reshape_4d(ctx, layer.bias, 1, 1, C, 1));
    }

    switch (layer.act) {
        case CONV_ACT_RELU: return ggml_relu(ctx, y);
        case CONV_ACT_SILU: return ggml_silu_inplace(ctx, y);
        case CONV_ACT_NONE:
        default:            return y;
    }
}
