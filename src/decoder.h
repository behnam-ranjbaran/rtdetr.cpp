#pragma once

#include "ggml.h"
#include "encoder.h" // hybrid_encoder_outputs


#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>




struct rtdetr_decoder_hparams {
    // model / decoder
    int num_classes        = 80;
    int hidden_dim         = 256;   // d_model
    int num_queries        = 300;

    // decoder layers
    int num_decoder_layers = 4;
    
    int num_heads          = 8;
    int ffn_dim            = 1024;


    float layer_norm_eps   = 1e-5f;
    float batch_norm_eps   = 1e-5f;

};

struct decoder_output {
    struct ggml_tensor *pred_logits ;
    struct ggml_tensor *pred_boxes  ;
};

struct bboxhead {
    ggml_tensor *l0_w ;
    ggml_tensor *l0_b ;

    ggml_tensor *l1_w ;
    ggml_tensor *l1_b ;

    ggml_tensor *l2_w ;
    ggml_tensor *l2_b ;
};

struct classhead {
    ggml_tensor *w ;
    ggml_tensor *b ;
};

struct queryposhead {
    ggml_tensor *l0_w ;
    ggml_tensor *l0_b ;

    ggml_tensor *l1_w ;
    ggml_tensor *l1_b ;
};

struct encproj {
    ggml_tensor *l_w ;
    ggml_tensor *l_b ;

    ggml_tensor *norm_w ;
    ggml_tensor *norm_b ;
};

// conv2d_layer / apply_conv2d come from common.h (included via encoder.h).
// NB: conv2d_layer defaults act=CONV_ACT_NONE, which is what decoder input_proj
// wants (1x1 conv + BN, no activation); the loader sets it explicitly anyway.

struct rtdetr_decoder_block {


    struct rtdetr_decoder_hparams hparams ;

    // self attention : Normal  
    struct ggml_tensor *norm1_w ;
    struct ggml_tensor *norm1_b ;

    struct ggml_tensor *qkv_w ;
    struct ggml_tensor *qkv_b ;

    struct ggml_tensor *proj_w ;
    struct ggml_tensor *proj_b ;

    // cross attention: MSDeformableAttention
    struct ggml_tensor *cross_sampling_offsets_w ;
    struct ggml_tensor *cross_sampling_offsets_b ;

    struct ggml_tensor *cross_attention_weights_w ;
    struct ggml_tensor *cross_attention_weights_b ;

    struct ggml_tensor *cross_value_proj_w ;
    struct ggml_tensor *cross_value_proj_b ;

    struct ggml_tensor *cross_output_proj_w ;
    struct ggml_tensor *cross_output_proj_b ;

    struct ggml_tensor *norm2_w ;
    struct ggml_tensor *norm2_b ;

    // FFN 
    struct ggml_tensor *mlp_lin1_w ;
    struct ggml_tensor *mlp_lin1_b ;

    struct ggml_tensor *mlp_lin2_w ;
    struct ggml_tensor *mlp_lin2_b ;

    // norm3
    struct ggml_tensor *norm3_w ;
    struct ggml_tensor *norm3_b ;
};


// ---------------------------------------------------------------------------
// RT-DETRv2 multi-scale deformable attention core  (method = "discrete")
//
//   port of deformable_attention_core_func_v2(..., method='discrete')
//
// In the "discrete" variant (used by the rtdetrv2 r34vd discrete model) the
// sampling locations are NOT bilinearly interpolated. Each normalized location
// is snapped to an integer pixel and the value at that pixel is gathered:
//
//     ix = clamp(int(loc_x * w + 0.5), 0, w-1)
//     iy = clamp(int(loc_y * h + 0.5), 0, h-1)
//     sampled = value[level][iy, ix]
//
// then accumulated over all (level, point) with the attention weights.
//
// Integer gather can't be expressed with the stock graph ops, so this is a
// CPU custom op (ggml_custom_4d). value / sampling_locations / attention_weights
// are passed as graph args (kept alive + computed before this node); the static
// geometry (level shapes, points-per-level) travels in userdata.
//
// Tensor layouts (ggml ne order, innermost first; batch size assumed 1):
//   value               : [c, n_head, value_length]              (== [bs,L,n_head,c])
//   sampling_locations  : [2, total_points, n_head, len_q]       (== [bs,len_q,n_head,total_points,2])
//   attention_weights   : [total_points, n_head, len_q]          (== [bs,len_q,n_head,total_points])
//   output              : [n_head*c, len_q]                      (== [bs,len_q,n_head*c])
//
// where total_points == sum(num_points_list) and the points of level l occupy
// the contiguous block [sum num_points[<l], + num_points[l]).
// ---------------------------------------------------------------------------
#define RTDETR_MAX_LEVELS 8

struct ms_deform_attn_cfg {
    int   n_head;
    int   c;               // head_dim (channels per head)
    int   n_levels = 3;
    int   len_q;           // number of decoder queries
    int   len_v;           // value_length == sum_l(H_l * W_l)
    int   bs;              // batch size (may be > 1)
    int   ref_dim;         // reference-point coords: 4 (box) or 2 (point)
    float offset_scale;    // MSDeformableAttention.offset_scale (default 0.5)
    int   spatial_h[RTDETR_MAX_LEVELS]; // per-level height (e.g. {20,40,80} for r34vd)
    int   spatial_w[RTDETR_MAX_LEVELS]; // per-level width  (== spatial_h for square levels)
    int   num_points[RTDETR_MAX_LEVELS];
};

static void ms_deform_attn_discrete_op(struct ggml_tensor * dst, int ith, int nth, void * userdata)
{
    const ms_deform_attn_cfg * cfg = (const ms_deform_attn_cfg *) userdata;

    const struct ggml_tensor * value   = dst->src[0]; // [c, n_head, len_v, bs]
    const struct ggml_tensor * offsets = dst->src[1]; // [2, sum_pts, n_head, len_q*bs]
    const struct ggml_tensor * attn    = dst->src[2]; // [sum_pts, n_head, len_q*bs]
    const struct ggml_tensor * refp    = dst->src[3]; // [ref_dim, len_q, bs]

    GGML_ASSERT(value->type   == GGML_TYPE_F32);
    GGML_ASSERT(offsets->type == GGML_TYPE_F32);
    GGML_ASSERT(attn->type    == GGML_TYPE_F32);
    GGML_ASSERT(refp->type    == GGML_TYPE_F32);
    GGML_ASSERT(dst->type     == GGML_TYPE_F32);

    const int   n_head       = cfg->n_head;
    const int   c            = cfg->c;
    const int   len_q        = cfg->len_q;
    const int   n_lvl        = cfg->n_levels;
    const int   bs           = cfg->bs;
    const int   ref_dim      = cfg->ref_dim;
    const float offset_scale = cfg->offset_scale;

    // prefix sums: value offset per level (in pixels) and point offset per level
    int lvl_val_off[RTDETR_MAX_LEVELS];
    int lvl_pnt_off[RTDETR_MAX_LEVELS];
    {
        int vacc = 0, pacc = 0;
        for (int l = 0; l < n_lvl; ++l) {
            lvl_val_off[l] = vacc;
            lvl_pnt_off[l] = pacc;
            vacc += cfg->spatial_h[l] * cfg->spatial_w[l];
            pacc += cfg->num_points[l];
        }
    }

    const char * v_data = (const char *) value->data;
    const char * o_data = (const char *) offsets->data;
    const char * a_data = (const char *) attn->data;
    const char * r_data = (const char *) refp->data;
    char       * d_data = (char *)       dst->data;

    // parallelize over the flattened (query, batch) index
    const int total = len_q * bs;
    for (int idx = ith; idx < total; idx += nth) {
        const int b  = idx / len_q;
        const int q  = idx % len_q;
        const int qb = b * len_q + q; // index along offsets ne[3] / attn ne[2]

        // reference point for this query (normalized): cx, cy [, w, h]
        const char * rp = r_data + (size_t) q * refp->nb[1] + (size_t) b * refp->nb[2];
        const float ref_x = *(const float *)(rp + (size_t) 0 * refp->nb[0]);
        const float ref_y = *(const float *)(rp + (size_t) 1 * refp->nb[0]);
        const float ref_w = ref_dim == 4 ? *(const float *)(rp + (size_t) 2 * refp->nb[0]) : 0.0f;
        const float ref_h = ref_dim == 4 ? *(const float *)(rp + (size_t) 3 * refp->nb[0]) : 0.0f;

        for (int h = 0; h < n_head; ++h) {
            // accumulate straight into the output slot for this (batch, query, head)
            float * out = (float *)(d_data + (size_t)(h * c) * dst->nb[0] + (size_t) q * dst->nb[1] + (size_t) b * dst->nb[2]);
            for (int ci = 0; ci < c; ++ci) out[ci] = 0.0f;

            for (int l = 0; l < n_lvl; ++l) {
                const int   H      = cfg->spatial_h[l];
                const int   W      = cfg->spatial_w[l];
                const int   np     = cfg->num_points[l];
                const float pscale = offset_scale / (float) np; // num_points_scale * offset_scale

                for (int p = 0; p < np; ++p) {
                    const int gp = lvl_pnt_off[l] + p; // global point index

                    const char * op = o_data + (size_t) gp * offsets->nb[1] + (size_t) h * offsets->nb[2] + (size_t) qb * offsets->nb[3];
                    const float off_x = *(const float *)(op + (size_t) 0 * offsets->nb[0]);
                    const float off_y = *(const float *)(op + (size_t) 1 * offsets->nb[0]);

                    // sampling location (MSDeformableAttention.forward):
                    //   4-coord (box)  : loc = ref_xy + offsets * (offset_scale/np) * ref_wh
                    //   2-coord (point): loc = ref_xy + offsets / [W, H]
                    float loc_x, loc_y;
                    if (ref_dim == 4) {
                        loc_x = ref_x + off_x * pscale * ref_w;
                        loc_y = ref_y + off_y * pscale * ref_h;
                    } else {
                        loc_x = ref_x + off_x / (float) W;
                        loc_y = ref_y + off_y / (float) H;
                    }

                    // discrete snap to integer pixel (matches `(loc*[w,h]+0.5).to(int64)`).
                    // NB: the reference clamps both axes to h-1 ("FIX ME for rectangle input");
                    // for square levels (the r34vd default) this is identical.
                    int ix = (int)(loc_x * W + 0.5f);
                    int iy = (int)(loc_y * H + 0.5f);
                    ix = ix < 0 ? 0 : (ix > W - 1 ? W - 1 : ix);
                    iy = iy < 0 ? 0 : (iy > H - 1 ? H - 1 : iy);

                    const int vpos = lvl_val_off[l] + iy * W + ix; // pixel index within len_v

                    const float w_attn = *(const float *)(a_data + (size_t) gp * attn->nb[0] + (size_t) h * attn->nb[1] + (size_t) qb * attn->nb[2]);

                    // value is contiguous in c (nb[0] == sizeof(float)) after the reshape
                    const float * vp = (const float *)(v_data + (size_t) h * value->nb[1] + (size_t) vpos * value->nb[2] + (size_t) b * value->nb[3]);
                    for (int ci = 0; ci < c; ++ci) out[ci] += w_attn * vp[ci];
                }
            }
        }
    }
}

// Build the discrete deformable-attention core into the graph. This fuses the
// MSDeformableAttention location computation (reference_points + offsets) with the
// discrete gather, because the per-point scaling / broadcast over heads can't be
// expressed within ggml's 4-D limit without constant tensors.
//   cfg must stay alive until the graph is computed (its address is captured).
// Returns [n_head*c, len_q, bs] : the flattened multi-head output, ready for output_proj.
static ggml_tensor * apply_ms_deformable_attention_v2_discrete(
    ggml_context * ctx0,
    ggml_tensor * value,               // [c, n_head, len_v, bs]
    ggml_tensor * sampling_offsets,    // [2, sum_pts, n_head, len_q*bs]
    ggml_tensor * attention_weights,   // [sum_pts, n_head, len_q*bs]  (already softmaxed)
    ggml_tensor * reference_points,    // [ref_dim, len_q, bs]
    const ms_deform_attn_cfg & cfg)
{
    GGML_ASSERT(value->ne[0] == cfg.c && value->ne[1] == cfg.n_head);
    GGML_ASSERT(value->ne[3] == cfg.bs);
    GGML_ASSERT(reference_points->ne[0] == cfg.ref_dim && reference_points->ne[1] == cfg.len_q);
    GGML_ASSERT(reference_points->ne[2] == cfg.bs);

    struct ggml_tensor * args[4] = { value, sampling_offsets, attention_weights, reference_points };

    return ggml_custom_4d(
        ctx0,
        GGML_TYPE_F32,
        (int64_t) cfg.n_head * cfg.c,   // ne0 = hidden_dim
        (int64_t) cfg.len_q,            // ne1
        (int64_t) cfg.bs,               // ne2
        1,
        args, 4,
        ms_deform_attn_discrete_op,
        GGML_N_TASKS_MAX,
        (void *) &cfg);
}


// RT-DETR decoder block: self-attention -> deformable cross-attention -> FFN.
//
// Self-attention is like the ViT encoder self-attention, but the positional
// information is the decoder query position embedding (query_pos), added only to
// the query and key inputs (NOT the value):
//
//     q = k = tgt + query_pos
//     v     = tgt
//     tgt   = norm1(tgt + self_attn(q, k, v))
//
// The combined qkv_w / qkv_b are the nn.MultiheadAttention in-proj weights, so we
// slice them into the q / k / v projections because q,k and v have different inputs.
//
//  tgt, query_pos    : [hidden_dim, num_queries, B]
//  memory            : [hidden_dim, len_v, B]      (flattened multi-level encoder output)
//  reference_points  : [ref_dim, num_queries, B]   (normalized, sigmoid'd; ref_dim == ca_cfg.ref_dim)
//  ca_cfg            : geometry for the deformable cross-attention; must outlive graph compute

static ggml_tensor * apply_rtdetr_decoder_block(
    ggml_context * ctx0,
    const rtdetr_decoder_block & layer,
    ggml_tensor * tgt,
    ggml_tensor * query_pos,
    ggml_tensor * memory,
    ggml_tensor * reference_points,
    const ms_deform_attn_cfg & ca_cfg)
{
    const auto & hparams   = layer.hparams;
    const int hidden_dim   = hparams.hidden_dim;
    const int num_heads    = hparams.num_heads;
    const int head_dim     = hidden_dim / num_heads;

    const int64_t N = tgt->ne[1]; // num_queries
    const int64_t B = tgt->ne[2]; // batch


    //self_attention

    // q = k = tgt + query_pos , v = tgt
    struct ggml_tensor * q_in = ggml_add(ctx0, tgt, query_pos);
    struct ggml_tensor * k_in = q_in;
    struct ggml_tensor * v_in = tgt;

    // split combined in-proj weight [hidden, 3*hidden] into q / k / v row blocks
    struct ggml_tensor * Wq = ggml_view_2d(ctx0, layer.qkv_w, hidden_dim, hidden_dim, layer.qkv_w->nb[1], 0 * hidden_dim * layer.qkv_w->nb[1]);
    struct ggml_tensor * Wk = ggml_view_2d(ctx0, layer.qkv_w, hidden_dim, hidden_dim, layer.qkv_w->nb[1], 1 * hidden_dim * layer.qkv_w->nb[1]);
    struct ggml_tensor * Wv = ggml_view_2d(ctx0, layer.qkv_w, hidden_dim, hidden_dim, layer.qkv_w->nb[1], 2 * hidden_dim * layer.qkv_w->nb[1]);

    // split combined in-proj bias [3*hidden] into q / k / v
    struct ggml_tensor * bq = ggml_view_1d(ctx0, layer.qkv_b, hidden_dim, 0 * hidden_dim * layer.qkv_b->nb[0]);
    struct ggml_tensor * bk = ggml_view_1d(ctx0, layer.qkv_b, hidden_dim, 1 * hidden_dim * layer.qkv_b->nb[0]);
    struct ggml_tensor * bv = ggml_view_1d(ctx0, layer.qkv_b, hidden_dim, 2 * hidden_dim * layer.qkv_b->nb[0]);

    struct ggml_tensor * Q = ggml_add(ctx0, ggml_mul_mat(ctx0, Wq, q_in), bq); // [hidden, N, B]
    struct ggml_tensor * K = ggml_add(ctx0, ggml_mul_mat(ctx0, Wk, k_in), bk); // [hidden, N, B]
    struct ggml_tensor * V = ggml_add(ctx0, ggml_mul_mat(ctx0, Wv, v_in), bv); // [hidden, N, B]

    // reshape into heads
    Q = ggml_reshape_4d(ctx0, Q, head_dim, num_heads, N, B);
    Q = ggml_cont(ctx0, ggml_permute(ctx0, Q, 0, 2, 1, 3));      // [head_dim, N, num_heads, B]
    Q = ggml_reshape_3d(ctx0, Q, head_dim, N, B * num_heads);

    K = ggml_reshape_4d(ctx0, K, head_dim, num_heads, N, B);
    K = ggml_cont(ctx0, ggml_permute(ctx0, K, 0, 2, 1, 3));      // [head_dim, N, num_heads, B]
    K = ggml_reshape_3d(ctx0, K, head_dim, N, B * num_heads);

    V = ggml_reshape_4d(ctx0, V, head_dim, num_heads, N, B);
    V = ggml_cont(ctx0, ggml_permute(ctx0, V, 1, 2, 0, 3));      // [N, head_dim, num_heads, B] (transposed)
    V = ggml_reshape_3d(ctx0, V, N, head_dim, B * num_heads);

    // scaled dot-product attention
    struct ggml_tensor * KQ        = ggml_mul_mat(ctx0, K, Q);   // [N, N, B*num_heads]
    struct ggml_tensor * KQ_scaled = ggml_scale_inplace(ctx0, KQ, 1.0f / sqrtf((float)head_dim));
    struct ggml_tensor * KQ_soft   = ggml_soft_max_inplace(ctx0, KQ_scaled);
    struct ggml_tensor * KQV       = ggml_mul_mat(ctx0, V, KQ_soft); // [head_dim, N, B*num_heads]

    // merge heads back -> [hidden, N, B]
    struct ggml_tensor * cur =
        ggml_reshape_3d(ctx0,
            ggml_cont(ctx0,
                ggml_permute(ctx0,
                    ggml_reshape_4d(ctx0, KQV, head_dim, N, num_heads, B),
                    0, 2, 1, 3)),
            hidden_dim, N, B);

    // output projection
    cur = ggml_add(ctx0, ggml_mul_mat(ctx0, layer.proj_w, cur), layer.proj_b);

    // residual + post-norm (norm1)
    cur = ggml_add(ctx0, cur, tgt);
    {
        cur = ggml_norm(ctx0, cur, hparams.layer_norm_eps);
        cur = ggml_mul(ctx0, cur, layer.norm1_w);
        cur = ggml_add(ctx0, cur, layer.norm1_b);
    }

    //cross_attention : MSDeformableAttention (discrete)
    //   tgt2 = cross_attn(with_pos_embed(tgt, query_pos), reference_points, memory)
    //   tgt  = norm2(tgt + tgt2)
    {
        struct ggml_tensor * residual = cur;                       // post-norm1 tgt
        struct ggml_tensor * q_ca     = ggml_add(ctx0, cur, query_pos); // with_pos_embed

        int sum_pts = 0;
        for (int l = 0; l < ca_cfg.n_levels; ++l) sum_pts += ca_cfg.num_points[l];
        const int64_t len_v = memory->ne[1];

        // value projection + split into heads : [c, n_head, len_v, B]
        struct ggml_tensor * value = ggml_add(ctx0, ggml_mul_mat(ctx0, layer.cross_value_proj_w, memory), layer.cross_value_proj_b);
        value = ggml_reshape_4d(ctx0, value, head_dim, num_heads, len_v, B);

        // sampling offsets : linear -> [n_head*sum_pts*2, N, B] -> [2, sum_pts, n_head, N*B]
        struct ggml_tensor * offsets = ggml_add(ctx0, ggml_mul_mat(ctx0, layer.cross_sampling_offsets_w, q_ca), layer.cross_sampling_offsets_b);
        offsets = ggml_reshape_4d(ctx0, offsets, 2, sum_pts, num_heads, N * B);

        // attention weights : linear -> [n_head*sum_pts, N, B] -> [sum_pts, n_head, N*B], softmax over points
        struct ggml_tensor * aw = ggml_add(ctx0, ggml_mul_mat(ctx0, layer.cross_attention_weights_w, q_ca), layer.cross_attention_weights_b);
        aw = ggml_reshape_3d(ctx0, aw, sum_pts, num_heads, N * B);
        aw = ggml_soft_max(ctx0, aw); // per (head, query): softmax across its sum_pts points

        // discrete deformable core (fuses location compute + gather) -> [hidden, N, B]
        struct ggml_tensor * attn_out = apply_ms_deformable_attention_v2_discrete(
            ctx0, value, offsets, aw, reference_points, ca_cfg);

        // output projection
        attn_out = ggml_add(ctx0, ggml_mul_mat(ctx0, layer.cross_output_proj_w, attn_out), layer.cross_output_proj_b);

        // residual + post-norm (norm2)
        cur = ggml_add(ctx0, residual, attn_out);
        cur = ggml_norm(ctx0, cur, hparams.layer_norm_eps);
        cur = ggml_mul(ctx0, cur, layer.norm2_w);
        cur = ggml_add(ctx0, cur, layer.norm2_b);
    }
    
    
    ///feed forward
    struct ggml_tensor * residual = cur;  

    cur = ggml_add(ctx0, ggml_mul_mat(ctx0, layer.mlp_lin1_w, cur), layer.mlp_lin1_b);
    cur = ggml_relu(ctx0 , cur);
    cur = ggml_add(ctx0, ggml_mul_mat(ctx0, layer.mlp_lin2_w, cur), layer.mlp_lin2_b);

    cur = ggml_add(ctx0, residual, cur);

    //norm3
    cur = ggml_norm(ctx0, cur, hparams.layer_norm_eps);
    cur = ggml_mul(ctx0, cur, layer.norm3_w);
    cur = ggml_add(ctx0, cur, layer.norm3_b);
    



    return cur;
}


///////////////////// quary selection /////////////////////

/// helper 

float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

float inverse_sigmoid_f(float x) {
    x = std::max(1e-4f, std::min(1.0f - 1e-4f, x));
    return logf(x / (1.0f - x));
}

bool is_valid_anchor(float x, float y, float w, float h) {
    constexpr float eps = 1e-2f;
    return x > eps && x < 1.0f - eps &&
           y > eps && y < 1.0f - eps &&
           w > eps && w < 1.0f - eps &&
           h > eps && h < 1.0f - eps;
}

struct rtdetr_decoder{

    rtdetr_decoder_hparams hparams ;
    conv2d_layer input_proj[3];      // per-scale projection applied to the encoder outputs
    encproj enc_output;          // enc_output    : Linear + LayerNorm (query-selection proj)
    bboxhead    enc_bbox_head;       // enc_bbox_head  : 3-layer MLP -> box delta for selection
    classhead   enc_scoure_head;     // enc_score_head : memory -> class logits (for top-k)
    rtdetr_decoder_block blocks[4];  // one block per decoder layer (num_decoder_layers)
    queryposhead quary_pos_head ;    // shared reference-point -> query-pos MLP (RT-DETRv2)
    bboxhead  bbox_head[4] ;         // per-layer box-refinement MLP (one per decoder layer)
    classhead class_head ;           // shared classification head (final logits)

};

// ===========================================================================
// Query selection + decoder driver.
//
// Pipeline (RT-DETRv2, inference only):
//   1. project + flatten the three encoder feature maps into a single
//      memory sequence [hidden, len_v, B] (level order C3->C4->C5).
//   2. generate grid anchors and a validity mask from the level shapes.
//   3. enc_output(memory) -> enc_score_head -> per-position class score;
//      pick the top-`num_queries` positions per batch.
//   4. gather the selected memory (target) and anchors; the initial reference
//      points are enc_bbox_head(target) + anchors[topk]. Then run the decoder
//      layers with iterative box refinement, and read out final logits / boxes.
//
// Simplifications vs the reference (documented so they can be lifted later):
//   * no learnt init query: target == gathered output_memory.
//   * class_head is shared (single head, final logits) rather than per-layer;
//     OK for inference with eval_idx == -1 (only the last layer's head is used).
// ===========================================================================

// static geometry for the anchor / valid-mask custom ops. Lives in userdata.
struct query_selection_cfg {
    int   n_levels;
    int   spatial_h[RTDETR_MAX_LEVELS];
    int   spatial_w[RTDETR_MAX_LEVELS];
    float grid_size; // base anchor wh at level 0 (doubles per level); RT-DETR default 0.05
    float eps;       // validity margin; RT-DETR default 0.01
};

// True iff every component of an anchor (cx, cy, w, h) is strictly inside
// (eps, 1-eps) -- the joint validity test from _generate_anchors.
static inline bool anchor_components_valid(const float c[4], float eps) {
    for (int k = 0; k < 4; ++k)
        if (!(c[k] > eps && c[k] < 1.0f - eps)) return false;
    return true;
}

// Fill one anchor (cx, cy, w, h, in inverse-sigmoid / "unact" space) per memory
// position, replicated across the batch. Invalid positions are pushed out with a
// large value (sigmoid(1e4) == 1), matching the reference's use of +inf.
//   dst : [4, len_v, B]
static void anchor_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    const query_selection_cfg * cfg = (const query_selection_cfg *) userdata;
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int len_v = (int) dst->ne[1];
    const int B     = (int) dst->ne[2];

    int off[RTDETR_MAX_LEVELS];
    { int acc = 0; for (int l = 0; l < cfg->n_levels; ++l) { off[l] = acc; acc += cfg->spatial_h[l] * cfg->spatial_w[l]; } }

    char * d = (char *) dst->data;
    for (int p = ith; p < len_v; p += nth) {
        int l = 0;
        while (l + 1 < cfg->n_levels && p >= off[l + 1]) ++l;
        const int W = cfg->spatial_w[l], H = cfg->spatial_h[l];
        const int local = p - off[l];
        const int i = local % W, j = local / W;

        float comp[4];
        comp[0] = (i + 0.5f) / (float) W;             // cx
        comp[1] = (j + 0.5f) / (float) H;             // cy
        comp[2] = comp[3] = cfg->grid_size * (float) (1 << l); // w, h
        const bool valid = anchor_components_valid(comp, cfg->eps);

        for (int b = 0; b < B; ++b)
            for (int k = 0; k < 4; ++k) {
                float * o = (float *)(d + (size_t) k * dst->nb[0] + (size_t) p * dst->nb[1] + (size_t) b * dst->nb[2]);
                *o = valid ? inverse_sigmoid_f(comp[k]) : 1e4f;
            }
    }
}

// 1.0 where the position's anchor is valid, else 0.0. dst : [1, len_v, B].
static void valid_mask_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    const query_selection_cfg * cfg = (const query_selection_cfg *) userdata;
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int len_v = (int) dst->ne[1];
    const int B     = (int) dst->ne[2];

    int off[RTDETR_MAX_LEVELS];
    { int acc = 0; for (int l = 0; l < cfg->n_levels; ++l) { off[l] = acc; acc += cfg->spatial_h[l] * cfg->spatial_w[l]; } }

    char * d = (char *) dst->data;
    for (int p = ith; p < len_v; p += nth) {
        int l = 0;
        while (l + 1 < cfg->n_levels && p >= off[l + 1]) ++l;
        const int W = cfg->spatial_w[l], H = cfg->spatial_h[l];
        const int local = p - off[l];
        float comp[4] = { (local % W + 0.5f) / (float) W, (local / W + 0.5f) / (float) H,
                          cfg->grid_size * (float)(1 << l), cfg->grid_size * (float)(1 << l) };
        const float m = anchor_components_valid(comp, cfg->eps) ? 1.0f : 0.0f;
        for (int b = 0; b < B; ++b)
            *(float *)(d + (size_t) p * dst->nb[1] + (size_t) b * dst->nb[2]) = m;
    }
}

// Per batch, score each position by its max class logit and emit the indices of
// the top-`num_queries` positions (descending). Indices address len_v.
//   src[0] : logits [num_classes, len_v, B]   ->   dst : [num_queries, B] (I32)
static void topk_op(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    (void) userdata;
    const struct ggml_tensor * logits = dst->src[0];
    GGML_ASSERT(logits->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type    == GGML_TYPE_I32);

    const int nc    = (int) logits->ne[0];
    const int len_v = (int) logits->ne[1];
    const int B     = (int) logits->ne[2];
    const int nq    = (int) dst->ne[0];

    const char * lp = (const char *) logits->data;
    char       * dp = (char *)       dst->data;

    std::vector<float> sc(len_v);
    std::vector<int>   ord(len_v);
    for (int b = ith; b < B; b += nth) {
        for (int p = 0; p < len_v; ++p) {
            float m = -std::numeric_limits<float>::infinity();
            for (int c = 0; c < nc; ++c) {
                const float v = *(const float *)(lp + (size_t) c * logits->nb[0] + (size_t) p * logits->nb[1] + (size_t) b * logits->nb[2]);
                if (v > m) m = v;
            }
            sc[p] = m;
            ord[p] = p;
        }
        std::partial_sort(ord.begin(), ord.begin() + nq, ord.end(),
                          [&](int a, int c) { return sc[a] > sc[c]; });
        for (int q = 0; q < nq; ++q)
            *(int32_t *)(dp + (size_t) q * dst->nb[0] + (size_t) b * dst->nb[1]) = ord[q];
    }
}

// element-wise inverse sigmoid (logit), used for the iterative box refinement.
static void inverse_sigmoid_map(struct ggml_tensor * dst, const struct ggml_tensor * a,
                                       int ith, int nth, void * userdata) {
    (void) userdata;
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(a));
    const int64_t n = ggml_nelements(a);
    const float * s = (const float *) a->data;
    float       * d = (float *)       dst->data;
    for (int64_t i = ith; i < n; i += nth) d[i] = inverse_sigmoid_f(s[i]);
}

// [W,H,C,B] conv map -> [C, W*H, B] sequence.
static ggml_tensor * dec_flatten_feat(ggml_context * ctx, ggml_tensor * t) {
    const int64_t W = t->ne[0], H = t->ne[1], C = t->ne[2], B = t->ne[3];
    t = ggml_reshape_3d(ctx, t, W * H, C, B);
    return ggml_cont(ctx, ggml_permute(ctx, t, 1, 0, 2, 3)); // [C, W*H, B]
}

decoder_output apply_decoder(ggml_context * ctx, const hybrid_encoder_outputs & encoder_output,
                             const rtdetr_decoder & model) {
    const auto & hp        = model.hparams;
    const int hidden_dim   = hp.hidden_dim;
    const int num_heads    = hp.num_heads;
    const int num_queries  = hp.num_queries;
    const int n_layers     = hp.num_decoder_layers;
    const float ln_eps     = hp.layer_norm_eps;

    // --- 1. project + flatten the three scales into one memory sequence ----
    // encoder outputs are conv maps [W,H,hidden,B]; level order C3(80)->C4(40)->C5(20).
    ggml_tensor * f3 = dec_flatten_feat(ctx, apply_conv2d(ctx, encoder_output.C3_attn, model.input_proj[0]));
    ggml_tensor * f4 = dec_flatten_feat(ctx, apply_conv2d(ctx, encoder_output.C4_attn, model.input_proj[1]));
    ggml_tensor * f5 = dec_flatten_feat(ctx, apply_conv2d(ctx, encoder_output.C5_attn, model.input_proj[2]));
    ggml_tensor * memory = ggml_concat(ctx, ggml_concat(ctx, f3, f4, 1), f5, 1); // [hidden, len_v, B]

    const int64_t len_v = memory->ne[1];
    const int64_t B     = memory->ne[2];

    // geometry shared by anchor generation and the deformable attention. Both
    // cfgs must outlive ggml_graph_compute (called by the caller), so they are
    // given static storage duration (single forward at a time).
    static query_selection_cfg qs;
    static ms_deform_attn_cfg  ca;
    const int lvl_h[3] = { (int) encoder_output.C3_attn->ne[1], (int) encoder_output.C4_attn->ne[1], (int) encoder_output.C5_attn->ne[1] };
    const int lvl_w[3] = { (int) encoder_output.C3_attn->ne[0], (int) encoder_output.C4_attn->ne[0], (int) encoder_output.C5_attn->ne[0] };

    qs.n_levels = 3; qs.grid_size = 0.05f; qs.eps = 0.01f;
    ca.n_head = num_heads; ca.c = hidden_dim / num_heads; ca.n_levels = 3;
    ca.len_q = num_queries; ca.len_v = (int) len_v; ca.bs = (int) B;
    ca.ref_dim = 4; ca.offset_scale = 0.5f;
    for (int l = 0; l < 3; ++l) {
        qs.spatial_h[l] = lvl_h[l]; qs.spatial_w[l] = lvl_w[l];
        ca.spatial_h[l] = lvl_h[l]; ca.spatial_w[l] = lvl_w[l];
        ca.num_points[l] = 4;
    }

    // --- 2. anchors + validity mask (static; sized off `memory`) ----------
    ggml_tensor * anchors = ggml_custom_4d(ctx, GGML_TYPE_F32, 4, len_v, B, 1,
                                           &memory, 1, anchor_op, GGML_N_TASKS_MAX, &qs);
    ggml_tensor * vmask   = ggml_custom_4d(ctx, GGML_TYPE_F32, 1, len_v, B, 1,
                                           &memory, 1, valid_mask_op, GGML_N_TASKS_MAX, &qs);

    // --- 3. enc_output -> scores -> top-k query selection ------------------
    ggml_tensor * mem_masked = ggml_mul(ctx, memory, vmask); // zero invalid positions'

    // enc_output : linear + layernorm
    ggml_tensor * out_memory = ggml_add(ctx, ggml_mul_mat(ctx, model.enc_output.l_w, mem_masked), model.enc_output.l_b);
    out_memory = ggml_norm(ctx, out_memory, ln_eps);
    out_memory = ggml_mul(ctx, out_memory, model.enc_output.norm_w);
    out_memory = ggml_add(ctx, out_memory, model.enc_output.norm_b);

    // enc_score_head : memory -> class logits  [num_classes, len_v, B]
    ggml_tensor * enc_logits = ggml_add(ctx, ggml_mul_mat(ctx, model.enc_scoure_head.w, out_memory), model.enc_scoure_head.b);

    ggml_tensor * topk_idx = ggml_custom_4d(ctx, GGML_TYPE_I32, num_queries, B, 1, 1,
                                            &enc_logits, 1, topk_op, GGML_N_TASKS_MAX, &qs); // [nq, B] I32

    ggml_tensor * target      = ggml_get_rows(ctx, out_memory, topk_idx); // [hidden, nq, B]
    ggml_tensor * topk_anchor = ggml_get_rows(ctx, anchors,    topk_idx); // [4, nq, B]

    // enc_bbox_head : 3-layer MLP on the selected memory, added to the anchors
    //   ref_unact = enc_bbox_head(target) + anchors[topk]
    const bboxhead & eh = model.enc_bbox_head;
    ggml_tensor * enc_box = ggml_relu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, eh.l0_w, target),  eh.l0_b));
    enc_box = ggml_relu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, eh.l1_w, enc_box), eh.l1_b));
    enc_box = ggml_add(ctx, ggml_mul_mat(ctx, eh.l2_w, enc_box), eh.l2_b);   // [4, nq, B]

    ggml_tensor * ref_unact = ggml_add(ctx, enc_box, topk_anchor);  // [4, nq, B]
    ggml_tensor * ref       = ggml_sigmoid(ctx, ref_unact);         // normalized cxcywh

    // --- 4. decoder layers with iterative box refinement -------------------
    ggml_tensor * tgt = target;
    for (int i = 0; i < n_layers; ++i) {
        // query_pos_head : reference points -> query-pos embedding (2-layer MLP, shared)
        const queryposhead & qp = model.quary_pos_head;
        ggml_tensor * qpos = ggml_relu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, qp.l0_w, ref), qp.l0_b));
        qpos = ggml_add(ctx, ggml_mul_mat(ctx, qp.l1_w, qpos), qp.l1_b); // [hidden, nq, B]

        tgt = apply_rtdetr_decoder_block(ctx, model.blocks[i], tgt, qpos, memory, ref, ca);

        // bbox_head[i] : box delta (3-layer MLP) -> iterative refinement in logit space
        const bboxhead & bh = model.bbox_head[i];
        ggml_tensor * dref = ggml_relu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, bh.l0_w, tgt),  bh.l0_b));
        dref = ggml_relu(ctx, ggml_add(ctx, ggml_mul_mat(ctx, bh.l1_w, dref), bh.l1_b));
        dref = ggml_add(ctx, ggml_mul_mat(ctx, bh.l2_w, dref), bh.l2_b);  // [4, nq, B]

        ggml_tensor * inv = ggml_map_custom1(ctx, ref, inverse_sigmoid_map, GGML_N_TASKS_MAX, NULL);
        ref = ggml_sigmoid(ctx, ggml_add(ctx, dref, inv));
    }

    decoder_output out;
    // class_head : final classification logits  [num_classes, nq, B]
    out.pred_logits = ggml_add(ctx, ggml_mul_mat(ctx, model.class_head.w, tgt), model.class_head.b);
    out.pred_boxes  = ref;                                                          // [4, nq, B]
    return out;
}
