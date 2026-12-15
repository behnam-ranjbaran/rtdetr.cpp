// Minimal debug driver: build a resnet_model with dummy weights, run
// apply_resnet on a dummy 640x640 input, feed C5 into the AIFI encoder, and
// print the shapes. Just enough to build the project and step through
// resnet.h / encoder.h in the debugger.

#include "ggml.h"
#include "ggml-cpu.h"

#include "resnet.h"
#include "encoder.h"
#include "decoder.h"

#include <cstdio>

// One conv+BN layer with zero-ish dummy params (we only care about shapes).
// BN params are 1D [out], matching the GGUF loader; apply_conv2d reshapes them.
static conv2d_layer make_conv(
        ggml_context * ctx, int64_t in, int64_t out, int64_t k,
        int stride, int padding, conv_activation act) {

    conv2d_layer l;
    l.stride     = stride;
    l.padding    = padding;
    l.batch_norm = true;
    l.act        = act;

    l.weight    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, k, k, in, out); // [KW,KH,IC,OC]
    l.bn_weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out);
    l.bn_bias   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out);
    l.bn_mean   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out);
    l.bn_var    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, out);

    // zero weights: keeps activations finite through all 34 layers so the
    // encoder's softmax doesn't see inf/NaN. This is a shape-only smoke test.
    ggml_set_f32(l.weight, 0.0f);
    ggml_set_f32(l.bn_weight, 1.0f);
    ggml_set_f32(l.bn_bias, 0.0f);
    ggml_set_f32(l.bn_mean, 0.0f);
    ggml_set_f32(l.bn_var, 1.0f); // avoid div-by-zero in sqrt
    return l;
}

// One BasicBlock. First block of a stage carries the stride + 1x1 downsample.
static basic_block_layer make_block(
        ggml_context * ctx, int64_t in, int64_t out, int stride,
        bool force_downsample = false) {

    basic_block_layer b;
    b.stride = stride;
    b.conv1  = make_conv(ctx, in,  out, 3, stride, 1, CONV_ACT_RELU);
    b.conv2  = make_conv(ctx, out, out, 3, 1,      1, CONV_ACT_NONE);

    b.has_downsample = force_downsample || (stride != 1) || (in != out);
    if (b.has_downsample) {
        b.downsample = make_conv(ctx, in, out, 1, 1, 0, CONV_ACT_NONE);
    }
    return b;
}

// Build a aifi_model with dummy weights sized for a C5 of `c5_ch` channels at a
// `feat`x`feat` grid. Allocates and fills the 2D sin-cos positional embedding.
static aifi_model make_encoder(ggml_context * ctx, int c5_ch, int feat) {
    aifi_model m;
    m.ctx = ctx;
    m.hparams.hidden_size = c5_ch; // encoder dim must match C5 channels

    const int C = m.hparams.hidden_size;
    const int S = feat * feat; // sequence length

    // positional embedding [C, S], filled in-place (leaf tensor with data)
    m.enc_img.pe = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, S);
    fill_pos_embed(m.enc_img.pe, C, feat, feat);

    m.enc_img.layers.resize(m.hparams.num_hidden_layers);
    for (auto & layer : m.enc_img.layers) {
        layer.norm1_w    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C);
        layer.norm1_b    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C);
        layer.qkv_w      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, 3 * C);
        layer.qkv_b      = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3 * C);
        layer.proj_w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, C);
        layer.proj_b     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C);
        layer.norm2_w    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C);
        layer.norm2_b    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C);
        layer.mlp_lin1_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, 4 * C);
        layer.mlp_lin1_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4 * C);
        layer.mlp_lin2_w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4 * C, C);
        layer.mlp_lin2_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C);

        ggml_set_f32(layer.norm1_w, 1.0f);
        ggml_set_f32(layer.norm1_b, 0.0f);
        ggml_set_f32(layer.qkv_w, 0.02f);
        ggml_set_f32(layer.qkv_b, 0.0f);
        ggml_set_f32(layer.proj_w, 0.02f);
        ggml_set_f32(layer.proj_b, 0.0f);
        ggml_set_f32(layer.norm2_w, 1.0f);
        ggml_set_f32(layer.norm2_b, 0.0f);
        ggml_set_f32(layer.mlp_lin1_w, 0.02f);
        ggml_set_f32(layer.mlp_lin1_b, 0.0f);
        ggml_set_f32(layer.mlp_lin2_w, 0.02f);
        ggml_set_f32(layer.mlp_lin2_b, 0.0f);
    }
    return m;
}

// --- hybrid-encoder dummy builders (shape-only smoke test) ---

// A KxK conv + BN with the given stride / activation. Padding is k/2 (1x1 -> 0,
// 3x3 -> 1). Zero weights keep activations finite, matching make_conv above.
static conv2d_layer make_cl(
        ggml_context * ctx, int64_t in, int64_t out, int64_t k,
        int stride, conv_activation act) {
    return make_conv(ctx, in, out, k, stride, /*pad=*/(int)(k / 2), act);
}

// CSPRepLayer: conv1/conv2 project 2*hidden -> inner (SiLU), n_bottlenecks
// RepVgg blocks (3x3 + 1x1, no activation) at inner, conv3 projects inner ->
// hidden (SiLU).
static RepCspBlock make_repcsp(ggml_context * ctx) {
    constexpr int64_t hidden = ccfm_hparams::hidden_dim;
    constexpr int64_t inner  = ccfm_hparams::inner_dim;
    RepCspBlock blk;
    blk.conv1 = make_cl(ctx, 2 * hidden, inner, 1, 1, CONV_ACT_SILU);
    for (int i = 0; i < ccfm_hparams::n_bottlenecks; ++i) {
        blk.bottleneck[i].conv1 = make_cl(ctx, inner, inner, 3, 1, CONV_ACT_NONE);
        blk.bottleneck[i].conv2 = make_cl(ctx, inner, inner, 1, 1, CONV_ACT_NONE);
    }
    blk.conv2 = make_cl(ctx, 2 * hidden, inner, 1, 1, CONV_ACT_SILU);
    blk.conv3 = make_cl(ctx, inner, hidden, 1, 1, CONV_ACT_SILU);
    return blk;
}

// CCFM neck: per-scale 1x1 s1 lateral, 3x3 s2 downsample (both SiLU), and
// FPN/PAN CSPRep blocks.
static ccfm_model make_ccfm(ggml_context * ctx) {
    constexpr int64_t hidden = ccfm_hparams::hidden_dim;
    ccfm_model m;
    for (int i = 0; i < ccfm_hparams::n_scales; ++i) {
        m.lateral[i]    = make_cl(ctx, hidden, hidden, 1, 1, CONV_ACT_SILU);
        m.downsample[i] = make_cl(ctx, hidden, hidden, 3, 2, CONV_ACT_SILU);
        m.fpn[i]        = make_repcsp(ctx);
        m.pan[i]        = make_repcsp(ctx);
    }
    return m;
}

// Full hybrid encoder: 1x1 input_proj for C3/C4/C5 (128/256/512 -> hidden_dim),
// AIFI on the projected p5 (`feat`x`feat` grid), and the CCFM neck.
static hybrid_encoder make_hybrid_encoder(ggml_context * ctx, int feat) {
    constexpr int hidden = (int) ccfm_hparams::hidden_dim;
    hybrid_encoder h;
    h.input_proj[0] = make_cl(ctx, 128, hidden, 1, 1, CONV_ACT_NONE);
    h.input_proj[1] = make_cl(ctx, 256, hidden, 1, 1, CONV_ACT_NONE);
    h.input_proj[2] = make_cl(ctx, 512, hidden, 1, 1, CONV_ACT_NONE);
    h.AIFI = make_encoder(ctx, hidden, feat);
    h.CCFM = make_ccfm(ctx);
    return h;
}

// --- decoder dummy builders (shape-only smoke test) ---

// Linear weight [in,out] = 0.02; bias / generic 1-D tensor filled with `v`.
static ggml_tensor * dec_w(ggml_context * ctx, int64_t in, int64_t out) {
    ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, in, out);
    ggml_set_f32(t, 0.02f);
    return t;
}
static ggml_tensor * dec_b(ggml_context * ctx, int64_t n, float v = 0.0f) {
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_set_f32(t, v);
    return t;
}

// 3-layer MLP head (bboxhead): hidden -> hidden -> hidden -> out.
static bboxhead make_mlp3(ggml_context * ctx, int hidden, int out) {
    bboxhead h;
    h.l0_w = dec_w(ctx, hidden, hidden); h.l0_b = dec_b(ctx, hidden);
    h.l1_w = dec_w(ctx, hidden, hidden); h.l1_b = dec_b(ctx, hidden);
    h.l2_w = dec_w(ctx, hidden, out);    h.l2_b = dec_b(ctx, out);
    return h;
}

static rtdetr_decoder_block make_dec_block(ggml_context * ctx, const rtdetr_decoder_hparams & hp) {
    const int hidden = hp.hidden_dim, heads = hp.num_heads, ffn = hp.ffn_dim;
    const int sum_pts = 4 * 3; // num_points {4,4,4}
    rtdetr_decoder_block b;
    b.hparams = hp;
    b.norm1_w = dec_b(ctx, hidden, 1.0f); b.norm1_b = dec_b(ctx, hidden);
    b.qkv_w   = dec_w(ctx, hidden, 3 * hidden); b.qkv_b = dec_b(ctx, 3 * hidden);
    b.proj_w  = dec_w(ctx, hidden, hidden); b.proj_b = dec_b(ctx, hidden);
    b.cross_sampling_offsets_w  = dec_w(ctx, hidden, heads * sum_pts * 2); b.cross_sampling_offsets_b  = dec_b(ctx, heads * sum_pts * 2);
    b.cross_attention_weights_w = dec_w(ctx, hidden, heads * sum_pts);     b.cross_attention_weights_b = dec_b(ctx, heads * sum_pts);
    b.cross_value_proj_w  = dec_w(ctx, hidden, hidden); b.cross_value_proj_b  = dec_b(ctx, hidden);
    b.cross_output_proj_w = dec_w(ctx, hidden, hidden); b.cross_output_proj_b = dec_b(ctx, hidden);
    b.norm2_w = dec_b(ctx, hidden, 1.0f); b.norm2_b = dec_b(ctx, hidden);
    b.mlp_lin1_w = dec_w(ctx, hidden, ffn); b.mlp_lin1_b = dec_b(ctx, ffn);
    b.mlp_lin2_w = dec_w(ctx, ffn, hidden); b.mlp_lin2_b = dec_b(ctx, hidden);
    b.norm3_w = dec_b(ctx, hidden, 1.0f); b.norm3_b = dec_b(ctx, hidden);
    return b;
}

// Full decoder with dummy weights. input_proj is Conv1x1+BN with NO activation.
static rtdetr_decoder make_decoder(ggml_context * ctx) {
    rtdetr_decoder m; // hparams defaults: hidden 256, heads 8, classes 80, queries 300, layers 4, ffn 1024
    const auto & hp = m.hparams;
    const int hidden = hp.hidden_dim, nc = hp.num_classes;

    for (int i = 0; i < 3; ++i)
        m.input_proj[i] = make_conv(ctx, hidden, hidden, 1, /*stride=*/1, /*pad=*/0, CONV_ACT_NONE);

    // enc_output : Linear + LayerNorm
    m.enc_output.l_w = dec_w(ctx, hidden, hidden); m.enc_output.l_b = dec_b(ctx, hidden);
    m.enc_output.norm_w = dec_b(ctx, hidden, 1.0f); m.enc_output.norm_b = dec_b(ctx, hidden);

    m.enc_bbox_head     = make_mlp3(ctx, hidden, 4);
    m.enc_scoure_head.w = dec_w(ctx, hidden, nc); m.enc_scoure_head.b = dec_b(ctx, nc);

    for (int i = 0; i < hp.num_decoder_layers; ++i)
        m.blocks[i] = make_dec_block(ctx, hp);

    // query_pos_head : MLP(4, 2*hidden, hidden), shared across layers
    m.quary_pos_head.l0_w = dec_w(ctx, 4, 2 * hidden);      m.quary_pos_head.l0_b = dec_b(ctx, 2 * hidden);
    m.quary_pos_head.l1_w = dec_w(ctx, 2 * hidden, hidden); m.quary_pos_head.l1_b = dec_b(ctx, hidden);

    for (int i = 0; i < hp.num_decoder_layers; ++i)
        m.bbox_head[i] = make_mlp3(ctx, hidden, 4);
    m.class_head.w = dec_w(ctx, hidden, nc); m.class_head.b = dec_b(ctx, nc);
    return m;
}

int main() {
    struct ggml_init_params params = {
        /*.mem_size   =*/ size_t(8) * 1024 * 1024 * 1024,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ false,
    };
    ggml_context * ctx = ggml_init(params);

    resnet_model model;
    const int32_t * dims = model.hparams.block_dims;   // {64,128,256,512}
    const int32_t * cnts = model.hparams.block_counts; // { 3,  4,  6,  3}

    // PResNet-vd stem: 3x3 s2, 3x3 s1, 3x3 s1.
    model.stem[0] = make_conv(ctx,  3, 32, 3, 2, 1, CONV_ACT_RELU);
    model.stem[1] = make_conv(ctx, 32, 32, 3, 1, 1, CONV_ACT_RELU);
    model.stem[2] = make_conv(ctx, 32, 64, 3, 1, 1, CONV_ACT_RELU);

    // 4 stages: stage 0 stride 1 (in 64), stages 1..3 stride 2.
    const int64_t in_ch[4]   = { 64, dims[0], dims[1], dims[2] };
    const int     strides[4] = {  1,       2,       2,       2 };
    for (int s = 0; s < 4; ++s) {
        for (int b = 0; b < cnts[s]; ++b) {
            const int64_t in = (b == 0) ? in_ch[s]   : dims[s];
            const int     st = (b == 0) ? strides[s] : 1;
            model.stages[s].blocks.push_back(make_block(ctx, in, dims[s], st, b == 0));
        }
    }

    // dummy input: [W,H,C,N] = [640,640,3,1]
    const int img = 640;
    ggml_tensor * input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, img, img, 3, 1);
    ggml_set_f32(input, 1.0f);

    // backbone -> C3/C4/C5
    resnet_outputs out = apply_resnet(ctx, input, model);

    // Hybrid encoder: input_proj (C3/C4/C5 -> hidden_dim) -> AIFI on p5 -> CCFM.
    // C5 is [W,H,512,1] at stride 32, so the AIFI grid is 640/32 = 20.
    const int c5_feat = (int) out.C5->ne[0]; // == ne[1], square grid
    hybrid_encoder henc = make_hybrid_encoder(ctx, c5_feat);
    hybrid_encoder_outputs henc_out = apply_hybrid_encoder(ctx, &out, henc);

    // Decoder: query selection + 4 decoder layers -> class logits / boxes.
    rtdetr_decoder dec = make_decoder(ctx);
    decoder_output dec_out = apply_decoder(ctx, henc_out, dec);

    // larger graph: the decoder adds many nodes on top of backbone + encoder.
    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, 1 << 16, /*grads=*/false);
    ggml_build_forward_expand(gf, out.C3);
    ggml_build_forward_expand(gf, out.C4);
    ggml_build_forward_expand(gf, out.C5);
    ggml_build_forward_expand(gf, henc_out.C3_attn);
    ggml_build_forward_expand(gf, henc_out.C4_attn);
    ggml_build_forward_expand(gf, henc_out.C5_attn);
    ggml_build_forward_expand(gf, dec_out.pred_logits);
    ggml_build_forward_expand(gf, dec_out.pred_boxes);
    ggml_graph_compute_with_ctx(ctx, gf, /*n_threads=*/4);

    auto print_shape = [](const char * name, ggml_tensor * t) {
        printf("%s: [%lld, %lld, %lld, %lld]\n", name,
               (long long)t->ne[0], (long long)t->ne[1],
               (long long)t->ne[2], (long long)t->ne[3]);
    };
    print_shape("C3     ", out.C3);
    print_shape("C4     ", out.C4);
    print_shape("C5     ", out.C5);
    print_shape("C3_attn", henc_out.C3_attn);
    print_shape("C4_attn", henc_out.C4_attn);
    print_shape("C5_attn", henc_out.C5_attn);
    print_shape("logits ", dec_out.pred_logits); // [num_classes, num_queries, B]
    print_shape("boxes  ", dec_out.pred_boxes);   // [4, num_queries, B]

    ggml_free(ctx);
    return 0;
}
