#pragma once

// RT-DETRv2 hybrid-encoder AIFI block.
//
// AIFI = "Attention-based Intra-scale Feature Interaction": a standard
// post-norm transformer encoder run on the flattened C5 feature map only (the
// highest-level, lowest-resolution scale). It adds a fixed 2D sine-cosine
// positional embedding, runs num_hidden_layers of MHSA + FFN, then reshapes the
// tokens back into a [W,H,C,1] feature map for the CCFM / decoder.
//
// No cls token and no classifier head: unlike a ViT this is a detection
// backbone stage, so every spatial token is kept.

#include "ggml.h"
#include "resnet.h" // resnet_outputs

#include <cmath>
#include <vector>

struct aifi_hparams
{
    int32_t hidden_size         = 256; // C5 channels == transformer dim
    int32_t num_hidden_layers   = 1;   // AIFI uses a single encoder layer
    int32_t num_attention_heads = 8;
    float   eps                 = 1e-5f;

    int32_t n_enc_head_dim() const { return hidden_size / num_attention_heads; }
};

struct aifi_block
{
    struct ggml_tensor *norm1_w;
    struct ggml_tensor *norm1_b;

    struct ggml_tensor *qkv_w;
    struct ggml_tensor *qkv_b;

    struct ggml_tensor *proj_w;
    struct ggml_tensor *proj_b;

    struct ggml_tensor *norm2_w;
    struct ggml_tensor *norm2_b;

    struct ggml_tensor *mlp_lin1_w;
    struct ggml_tensor *mlp_lin1_b;

    struct ggml_tensor *mlp_lin2_w;
    struct ggml_tensor *mlp_lin2_b;
};

struct aifi_image_encoder
{
    struct ggml_tensor *pe; // 2D sine-cosine positional embedding [C, W*H, 1, 1]

    std::vector<aifi_block> layers;
};

struct aifi_model
{
    aifi_hparams hparams;

    aifi_image_encoder enc_img;

    struct ggml_context *ctx;
};

// Fill a 2D sine-cosine positional embedding in-place.
//
// `pos` must be a [hidden_dim, h_feat*w_feat] F32 tensor with allocated data.
// Each token at grid position (x, y) gets a 4-way split embedding:
// [sin(x), cos(x), sin(y), cos(y)], matching RT-DETR's build_2d_sincos_pos_embed.
// Token order is row-major over (x, y) -> index = x * h_feat + y, the same
// flatten order used below when reshaping the feature map to tokens.
inline void fill_pos_embed(
        ggml_tensor * pos,
        int           hidden_dim,
        int           h_feat,
        int           w_feat) {
    const int seq_len = h_feat * w_feat;

    GGML_ASSERT(pos != nullptr);
    GGML_ASSERT(pos->ne[0] == hidden_dim);
    GGML_ASSERT(pos->ne[1] == seq_len);
    GGML_ASSERT(pos->data != nullptr);
    GGML_ASSERT(hidden_dim % 4 == 0); // need a clean 4-way split

    float * data = (float *) pos->data;

    const int pos_dim = hidden_dim / 4;

    for (int x = 0; x < w_feat; ++x) {
        for (int y = 0; y < h_feat; ++y) {
            const int pos_index = x * h_feat + y;
            float * row = data + (size_t) pos_index * hidden_dim;

            for (int i = 0; i < pos_dim; ++i) {
                const float omega = 1.0f / powf(10000.0f, (float) i / (float) pos_dim);
                row[i]               = sinf((float) x * omega);
                row[pos_dim + i]     = cosf((float) x * omega);
                row[2 * pos_dim + i] = sinf((float) y * omega);
                row[3 * pos_dim + i] = cosf((float) y * omega);
            }
        }
    }
}


//
// AIFI encoder
//
// x is the C5 feature map [W, H, C, 1] with C == hidden_size. Returns the
// encoded feature map in the same [W, H, C, 1] layout.
inline ggml_tensor * apply_encoder(
        ggml_context    * ctx,
        ggml_tensor     * x,
        const aifi_model & model)
{
    const auto & hparams = model.hparams;
    const auto & enc     = model.enc_img;

    const int32_t hidden_size         = hparams.hidden_size;
    const int32_t num_hidden_layers   = hparams.num_hidden_layers;
    const int32_t num_attention_heads = hparams.num_attention_heads;
    const int32_t n_enc_head_dim      = hparams.n_enc_head_dim();

    const int64_t W = x->ne[0];
    const int64_t H = x->ne[1];
    const int64_t B = x->ne[3];

    // flatten the feature map to a token sequence:
    // [W, H, C, B] -> [C, W, H, B] -> [C, W*H, B]. The backbone output is
    // channel-last (channels in ne[2]), so permute channels to ne[0] first.
    ggml_tensor * cur = ggml_cont(ctx, ggml_permute(ctx, x, 1, 2, 0, 3)); // [C, W, H, B]
    cur = ggml_reshape_3d(ctx, cur, hidden_size, W * H, B);               // [C, W*H, B]

    const int64_t S = W * H; // sequence length

    struct ggml_tensor * inpL = cur;

    for (int il = 0; il < num_hidden_layers; ++il)
    {
        const auto & layer = enc.layers[il];

        // --- self-attention ---
        {
            // Official AIFI adds position only to Q/K, not to V:
            //   q = k = src + pos_embed, value = src.
            struct ggml_tensor * qk_in = ggml_add(ctx, inpL, enc.pe);

            struct ggml_tensor * Wq = ggml_view_2d(ctx, layer.qkv_w, hidden_size, hidden_size, layer.qkv_w->nb[1], 0 * hidden_size * layer.qkv_w->nb[1]);
            struct ggml_tensor * Wk = ggml_view_2d(ctx, layer.qkv_w, hidden_size, hidden_size, layer.qkv_w->nb[1], 1 * hidden_size * layer.qkv_w->nb[1]);
            struct ggml_tensor * Wv = ggml_view_2d(ctx, layer.qkv_w, hidden_size, hidden_size, layer.qkv_w->nb[1], 2 * hidden_size * layer.qkv_w->nb[1]);

            struct ggml_tensor * bq = ggml_view_1d(ctx, layer.qkv_b, hidden_size, 0 * hidden_size * layer.qkv_b->nb[0]);
            struct ggml_tensor * bk = ggml_view_1d(ctx, layer.qkv_b, hidden_size, 1 * hidden_size * layer.qkv_b->nb[0]);
            struct ggml_tensor * bv = ggml_view_1d(ctx, layer.qkv_b, hidden_size, 2 * hidden_size * layer.qkv_b->nb[0]);

            struct ggml_tensor * Q = ggml_add(ctx, ggml_mul_mat(ctx, Wq, qk_in), bq);
            struct ggml_tensor * K = ggml_add(ctx, ggml_mul_mat(ctx, Wk, qk_in), bk);
            struct ggml_tensor * V = ggml_add(ctx, ggml_mul_mat(ctx, Wv, inpL),  bv);

            Q = ggml_reshape_4d(ctx, Q, n_enc_head_dim, num_attention_heads, S, B);
            Q = ggml_cont(ctx, ggml_permute(ctx, Q, 0, 2, 1, 3));
            Q = ggml_reshape_3d(ctx, Q, n_enc_head_dim, S, B * num_attention_heads);

            K = ggml_reshape_4d(ctx, K, n_enc_head_dim, num_attention_heads, S, B);
            K = ggml_cont(ctx, ggml_permute(ctx, K, 0, 2, 1, 3));
            K = ggml_reshape_3d(ctx, K, n_enc_head_dim, S, B * num_attention_heads);

            V = ggml_reshape_4d(ctx, V, n_enc_head_dim, num_attention_heads, S, B);
            V = ggml_cont(ctx, ggml_permute(ctx, V, 1, 2, 0, 3)); // transposed: [S, head_dim, ...]
            V = ggml_reshape_3d(ctx, V, S, n_enc_head_dim, B * num_attention_heads);

            // attention = softmax(QK^T / sqrt(d)) V  (scale fused into soft_max)
            struct ggml_tensor *KQ = ggml_mul_mat(ctx, K, Q);
            KQ = ggml_soft_max_ext(ctx, KQ, NULL, 1.0f / sqrtf((float) n_enc_head_dim), 0.0f);

            struct ggml_tensor *KQV = ggml_mul_mat(ctx, V, KQ);

            // merge heads back: [head_dim, S, heads, B] -> [C, S, B]
            cur = ggml_reshape_4d(ctx, KQV, n_enc_head_dim, S, num_attention_heads, B);
            cur = ggml_cont(ctx, ggml_permute(ctx, cur, 0, 2, 1, 3));
            cur = ggml_reshape_3d(ctx, cur, hidden_size, S, B);

            // output projection
            cur = ggml_mul_mat(ctx, layer.proj_w, cur);
            cur = ggml_add_inplace(ctx, cur, layer.proj_b);
        }

        // residual after attention, then post-norm
        cur = ggml_add(ctx, cur, inpL);
        cur = ggml_norm(ctx, cur, hparams.eps);
        cur = ggml_mul(ctx, cur, layer.norm1_w);
        cur = ggml_add_inplace(ctx, cur, layer.norm1_b);

        struct ggml_tensor *inpFF = cur;

        // --- feed-forward network ---
        {
            // fc1 -> GELU -> fc2
            cur = ggml_mul_mat(ctx, layer.mlp_lin1_w, inpFF);
            cur = ggml_add_inplace(ctx, cur, layer.mlp_lin1_b);
            cur = ggml_gelu(ctx, cur);
            cur = ggml_mul_mat(ctx, layer.mlp_lin2_w, cur);
            cur = ggml_add_inplace(ctx, cur, layer.mlp_lin2_b);
        }

        // residual after FFN, then post-norm
        cur = ggml_add(ctx, cur, inpFF);
        cur = ggml_norm(ctx, cur, hparams.eps);
        cur = ggml_mul(ctx, cur, layer.norm2_w);
        inpL = ggml_add_inplace(ctx, cur, layer.norm2_b);
    }

    cur = ggml_cont(ctx, inpL);

    // reshape tokens back to a feature map: [C, W*H, B] -> [C, W, H, B] -> [W, H, C, B]
    cur = ggml_reshape_4d(ctx, cur, hidden_size, W, H, B);
    cur = ggml_cont(ctx, ggml_permute(ctx, cur, 2, 0, 1, 3));

    return cur;
}

//////////////////////////////////////////////CCFM //////////////////////////////////////
//
// CCFM = "CNN-based Cross-scale Feature-fusion Module": the FPN/PAN neck of
// RT-DETRv2's hybrid encoder. It fuses the three projected backbone scales
// (P3/P4/P5, all hidden_dim channels) top-down then bottom-up using
// CSPRepLayers, and returns the three fused feature maps fed to the decoder.
//
// conv2d_layer / apply_conv2d come from common.h (via resnet.h, included above).
// Each conv's stride / padding / activation lives in the struct and is set at
// load time, so the apply helpers below no longer take them as arguments.

// CCFM neck shapes. n_scales / n_bottlenecks are used as array bounds, so they
// stay compile-time constants; hidden_dim is the fused-feature channel width and
// inner_dim the CSPRep bottleneck width. Per-level spatial sizes are not stored:
// ggml infers them from the tensors at graph-build time.
struct ccfm_hparams {
    static constexpr int     n_scales      = 2;   // fusion steps per direction (3 levels)
    static constexpr int     n_bottlenecks = 3;   // RepVgg blocks per CSPRepLayer
    static constexpr int64_t hidden_dim    = 256;
    static constexpr int64_t inner_dim     = 128;
};

struct RepVggBlock {
    conv2d_layer conv1; // 3x3, BN, no activation (SiLU runs after the add)
    conv2d_layer conv2; // 1x1, BN, no activation
};

struct RepCspBlock {
    conv2d_layer conv1;
    RepVggBlock bottleneck[ccfm_hparams::n_bottlenecks];
    conv2d_layer conv2;
    conv2d_layer conv3;
};

struct ccfm_model{
    conv2d_layer lateral[ccfm_hparams::n_scales];
    RepCspBlock fpn[ccfm_hparams::n_scales];
    conv2d_layer downsample[ccfm_hparams::n_scales];
    RepCspBlock pan[ccfm_hparams::n_scales];
};


struct ccfm_output{
    ggml_tensor * p3_out ;
    ggml_tensor * p4_out ;
    ggml_tensor * p5_out ;
};




ggml_tensor * upsample2_nearest(ggml_context * ctx, ggml_tensor * x) {
    return ggml_upscale(ctx, x, 2, GGML_SCALE_MODE_NEAREST);
}

ggml_tensor * concat_channels(
        ggml_context * ctx,
        ggml_tensor  * a,
        ggml_tensor  * b) {
    GGML_ASSERT(a->ne[0] == b->ne[0]);
    GGML_ASSERT(a->ne[1] == b->ne[1]);
    GGML_ASSERT(a->ne[3] == b->ne[3]);

    return ggml_concat(ctx, a, b, 2);
}

// CSPRepLayer: conv1 splits into a residual path and a stack of RepVgg blocks,
// then conv2 (the second split) is added back and conv3 projects to hidden_dim.
// Each conv's kernel / stride / padding / activation is baked into its
// conv2d_layer at load time. The RepVgg blocks fuse a 3x3 and a 1x1 conv (both
// conv+BN, no activation) and apply SiLU after the add.
ggml_tensor * rep_csp_block(
        ggml_context      * ctx,
        ggml_tensor       * x,
        const RepCspBlock & block) {
    ggml_tensor * y = apply_conv2d(ctx, x, block.conv1);

    for (int i = 0; i < ccfm_hparams::n_bottlenecks; ++i) {
        ggml_tensor * y3 = apply_conv2d(ctx, y, block.bottleneck[i].conv1); // 3x3, no act
        ggml_tensor * y1 = apply_conv2d(ctx, y, block.bottleneck[i].conv2); // 1x1, no act
        y = ggml_silu_inplace(ctx, ggml_add(ctx, y3, y1));
    }

    ggml_tensor * residual = apply_conv2d(ctx, x, block.conv2);
    y = ggml_add_inplace(ctx, y, residual);

    return apply_conv2d(ctx, y, block.conv3);
}



ccfm_output apply_ccfm(
        ggml_context  * ctx,
        ggml_tensor   * p5_aifi,
        ggml_tensor   * p4_proj,
        ggml_tensor   * p3_proj,
        const  ccfm_model &ccfm ){

    // Per-conv kernel / stride / padding / activation (1x1 s1 SiLU laterals,
    // 3x3 s2 SiLU downsamples) are baked into each conv2d_layer at load time.
    ggml_tensor * lateral0 = apply_conv2d(ctx, p5_aifi, ccfm.lateral[0]);

    ggml_tensor * up0 = upsample2_nearest(ctx, lateral0);
    ggml_tensor * cat0 = concat_channels(ctx, up0, p4_proj);
    ggml_tensor * fpn0 = rep_csp_block(ctx, cat0, ccfm.fpn[0]);

    ggml_tensor * lateral1 = apply_conv2d(ctx, fpn0, ccfm.lateral[1]);

    ggml_tensor * up1 = upsample2_nearest(ctx, lateral1);
    ggml_tensor * cat1 = concat_channels(ctx, up1, p3_proj);
    ggml_tensor * fpn1 = rep_csp_block(ctx, cat1, ccfm.fpn[1]);

    ggml_tensor * down0 = apply_conv2d(ctx, fpn1, ccfm.downsample[0]);
    ggml_tensor * cat2 = concat_channels(ctx, down0, lateral1);
    ggml_tensor * pan0 = rep_csp_block(ctx, cat2, ccfm.pan[0]);

    ggml_tensor * down1 = apply_conv2d(ctx, pan0, ccfm.downsample[1]);
    ggml_tensor * cat3 = concat_channels(ctx, down1, lateral0);
    ggml_tensor * pan1 = rep_csp_block(ctx, cat3, ccfm.pan[1]);

    // FPN top-down output is the finest P3; PAN bottom-up produces P4 then P5.
    ccfm_output outputs;
    outputs.p3_out = fpn1;
    outputs.p4_out = pan0;
    outputs.p5_out = pan1;
    return outputs;
}


////////////////////////////////////////////////////// Hybrid Encoder ////////////////////////////////////////////


struct hybrid_encoder
{
     /* data */
    conv2d_layer input_proj[3] ; // per-scale 1x1 conv + BN, no activation
    aifi_model  AIFI  ;
    ccfm_model CCFM ;
    
};

struct hybrid_encoder_outputs {
     struct ggml_tensor * C3_attn ;
     struct ggml_tensor * C4_attn ; 
     struct ggml_tensor * C5_attn ;
        };

hybrid_encoder_outputs apply_hybrid_encoder(
                                ggml_context  * ctx,
                                resnet_outputs * resnet_outputs ,
                                const hybrid_encoder & hybrid_encoder) {
         
    ggml_tensor * C3 = resnet_outputs -> C3;
    ggml_tensor * C4 = resnet_outputs -> C4;
    ggml_tensor * C5 = resnet_outputs -> C5;
    

    // project each backbone scale to hidden_dim channels (1x1 conv + BN, no act).
    ggml_tensor * p3 = apply_conv2d(ctx, C3, hybrid_encoder.input_proj[0]);
    ggml_tensor * p4 = apply_conv2d(ctx, C4, hybrid_encoder.input_proj[1]);
    ggml_tensor * p5 = apply_conv2d(ctx, C5, hybrid_encoder.input_proj[2]);

    // AIFI runs on the projected top level (p5) only; its output replaces p5
    // as the highest-scale input to the CCFM neck.
    ggml_tensor * p5_aifi = apply_encoder(ctx, p5, hybrid_encoder.AIFI);

    ccfm_output fused = apply_ccfm(ctx, p5_aifi, p4, p3, hybrid_encoder.CCFM);

    hybrid_encoder_outputs out;
    out.C3_attn = fused.p3_out;
    out.C4_attn = fused.p4_out;
    out.C5_attn = fused.p5_out;

    return out;
}
        
        
