#include "ggml.h" 



#define _USE_MATH_DEFINES
#define _CRT_SECURE_NO_DEPRECATE // Disables ridiculous "unsafe" warnigns on Windows

#include "ggml.h"
#include "ggml-cpu.h"   // ggml_graph_plan / ggml_graph_compute(_with_ctx)
#include "ggml-alloc.h"
#include "ggml-backend.h" // ggml_backend_cpu_buffer_type for the graph allocator
#include "gguf.h"
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"        // stb image load (ggml/examples, on the include path)
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"  // stb image write (for the annotated output)

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include <thread>
#include <cinttypes>
#include <algorithm>
#include <chrono>


#include "resnet.h"
#include "encoder.h"
#include "decoder.h"

// RGB uint8 image
struct image_u8
{
    int nx;
    int ny;

    std::vector<uint8_t> data;
};

// RGB float32 image
// Memory layout: RGBRGBRGB...
struct image_f32
{
    int nx;
    int ny;

    std::vector<float> data;
};

struct point {
    float x;
    float y;
};

struct box {
    float x1;
    float y1;
    float x2;
    float y2;
};

//
// Helpers
//

void print_t_f32(const char *title, struct ggml_tensor *t, int n = 10)
{
    printf("%s\n", title);
    float *data = (float *)t->data;
    printf("dims: % " PRId64 " % " PRId64 " % " PRId64 " % " PRId64 " f32\n", t->ne[0], t->ne[1], t->ne[2], t->ne[3]);
    printf("First & Last %d elements:\n", n);
    for (int i = 0; i < std::min((int)(t->ne[0] * t->ne[1]), n); i++)
    {
        printf("%.5f ", data[i]);
        if (i != 0 && i % t->ne[0] == 0)
        {
            printf("\n");
        }
    }
    printf("\n");
    for (int i = 0; i < std::min((int)(t->ne[0] * t->ne[1]), n); i++)
    {
        printf("%.5f ", data[ggml_nelements(t) - n + i]);
        if ((ggml_nelements(t) - n + i) % t->ne[0] == 0)
        {
            printf("\n");
        }
    }
    printf("\n");
    double sum = 0.0;
    for (int i = 0; i < ggml_nelements(t); i++)
    {
        sum += data[i];
    }
    printf("sum:  %f\n\n", sum);
}

static void ggml_disconnect_node_from_graph(ggml_tensor *t)
{
    t->op = GGML_OP_NONE;
    for (int i = 0; i < GGML_MAX_SRC; i++)
    {
        t->src[i] = NULL;
    }
}


// load image from a file(uses stbi_load)
bool load_image_from_file(const std::string &fname, image_u8 &img)
{
    int nx, ny, nc;
    auto data = stbi_load(fname.c_str(), &nx, &ny, &nc, 3);
    if (!data)
    {
        fprintf(stderr, "%s: failed to load '%s'\n", __func__, fname.c_str());
        return false;
    }

    img.nx = nx;
    img.ny = ny;
    img.data.resize(nx * ny * 3);
    memcpy(img.data.data(), data, nx * ny * 3);

    stbi_image_free(data);

    return true;
}

// RT-DETRv2 preprocessing: bilinear resize to img_size x img_size (a plain
// square resize, no aspect-ratio padding) then scale to [0,1]. RT-DETRv2 applies
// NO ImageNet mean/std normalization -- just /255 on RGB. The result is written
// channel-planar into `dst` in ggml's [W,H,C,1] layout (x fastest, then y, then
// c): dst[c*S*S + y*S + x].
void rtdetr_preprocess(const image_u8 & img, int img_size, std::vector<float> & dst) {
    const int nx = img.nx, ny = img.ny, S = img_size;
    dst.resize((size_t) 3 * S * S);

    const float sx_ratio = (float) nx / S;
    const float sy_ratio = (float) ny / S;

    for (int y = 0; y < S; ++y) {
        for (int x = 0; x < S; ++x) {
            // cv2.resize INTER_LINEAR half-pixel mapping, with the source
            // coordinate clamped to [0, n-1] so border weights never go negative.
            const float fx = std::min((float) nx - 1.0f, std::max(0.0f, (x + 0.5f) * sx_ratio - 0.5f));
            const float fy = std::min((float) ny - 1.0f, std::max(0.0f, (y + 0.5f) * sy_ratio - 0.5f));
            const int x0 = (int) std::floor(fx);
            const int y0 = (int) std::floor(fy);
            const int x1 = std::min(x0 + 1, nx - 1);
            const int y1 = std::min(y0 + 1, ny - 1);
            const float dx = fx - x0, dy = fy - y0;

            for (int c = 0; c < 3; ++c) {
                const float v00 = img.data[3 * (y0 * nx + x0) + c];
                const float v01 = img.data[3 * (y0 * nx + x1) + c];
                const float v10 = img.data[3 * (y1 * nx + x0) + c];
                const float v11 = img.data[3 * (y1 * nx + x1) + c];
                const float v0 = v00 * (1.0f - dx) + v01 * dx;
                const float v1 = v10 * (1.0f - dx) + v11 * dx;
                const float v  = v0 * (1.0f - dy) + v1 * dy;
                dst[(size_t) c * S * S + (size_t) y * S + x] = v / 255.0f;
            }
        }
    }
}


struct rtdetr_hparams {
    int input_size = 640;  // square input resolution (input_size x input_size)
};

struct rtdetr {

    rtdetr_hparams hparams ;
    //backbone
    resnet_model backbone;
    //encoder
    hybrid_encoder encoder;
    //decoder
    rtdetr_decoder decoder ;

    // owns the tensors bound below: ctx_w holds the weights read from the GGUF
    // file, ctx_aux holds tensors we synthesize at load time (the AIFI 2D
    // sin-cos positional embedding, which is not stored in the checkpoint).
    ggml_context * ctx_w   = nullptr;
    ggml_context * ctx_aux = nullptr;
};

// ===========================================================================
// Weight loading (GGUF)
//
// gguf_init_from_file with no_alloc=false reads every tensor's data into a
// freshly-created ggml_context (model.ctx_w). We then walk the model structure
// and point each field at the loaded tensor, looked up by name. The names
// mirror the PyTorch state_dict layout so the Python convert script is close to
// a 1:1 dump:
//
//   conv+BN block "<p>":   <p>.weight, <p>.bn.weight (gamma), <p>.bn.bias (beta),
//                          <p>.bn.running_mean, <p>.bn.running_var
//   linear "<p>":          <p>.weight, <p>.bias
//
// Architectural attributes that are NOT in the file (conv stride/padding,
// whether a ReLU runs, block strides, downsample presence) are set here to
// match the architecture, exactly as the dummy builders in main.cpp do.
// ===========================================================================

namespace {

// Fetch a tensor by name; throw (caught at the top of the loader) if absent so
// a malformed/mismatched checkpoint fails loudly instead of using a null ptr.
ggml_tensor * w_get(ggml_context * ctx, const std::string & name) {
    ggml_tensor * t = ggml_get_tensor(ctx, name.c_str());
    if (t == nullptr) {
        throw std::runtime_error("rtdetr_model_load: missing tensor '" + name + "'");
    }
    return t;
}

// Precompute BatchNorm's per-channel affine form at load time, in place, so
// inference runs only  y = y * scale + shift  (two passes; see apply_conv2d)
// instead of BN's sqrt/div/sub/mul/add at every forward. BN stays a separate
// layer -- nothing is folded into the conv weights. Per channel c:
//   bn_weight[c] := scale = gamma / sqrt(var + eps)
//   bn_bias[c]   := shift = beta  - mean * scale
// bn_mean/bn_var are no longer read after this.

void precompute_bn_affine(conv2d_layer & l) {
    GGML_ASSERT(l.bn_weight->type == GGML_TYPE_F32);

    const int64_t C = l.bn_weight->ne[0];

    float * gamma = (float *) l.bn_weight->data; // overwritten with scale
    float * beta  = (float *) l.bn_bias->data;   // overwritten with shift
    float * mean  = (float *) l.bn_mean->data;
    float * var   = (float *) l.bn_var->data;

    for (int64_t c = 0; c < C; ++c) {
        const float scale = gamma[c] / sqrtf(var[c] + l.bn_eps);
        gamma[c] = scale;
        beta[c]  = beta[c] - mean[c] * scale;
    }
}

// conv2d_layer (common.h): conv weight + BN params, with architectural
// stride/padding/activation supplied by the caller.
void bind_conv2d(ggml_context * w, const std::string & p, conv2d_layer & l,
                 int stride, int padding, conv_activation act) {
    l.stride     = stride;
    l.padding    = padding;
    l.batch_norm = true;
    l.act        = act;
    l.weight     = w_get(w, p + ".weight");
    l.bn_weight  = w_get(w, p + ".bn.weight");        // BN gamma
    l.bn_bias    = w_get(w, p + ".bn.bias");          // BN beta
    l.bn_mean    = w_get(w, p + ".bn.running_mean");
    l.bn_var     = w_get(w, p + ".bn.running_var");

    precompute_bn_affine(l); // bake BN scale/shift at load; inference does mul+add
}

// 3-layer MLP head: <p>.{0,1,2}.{weight,bias}
void bind_mlp3(ggml_context * w, const std::string & p, bboxhead & h) {
    h.l0_w = w_get(w, p + ".0.weight"); h.l0_b = w_get(w, p + ".0.bias");
    h.l1_w = w_get(w, p + ".1.weight"); h.l1_b = w_get(w, p + ".1.bias");
    h.l2_w = w_get(w, p + ".2.weight"); h.l2_b = w_get(w, p + ".2.bias");
}

// One RepCspBlock: conv1/conv2/conv3 are 1x1 s1 + SiLU; each RepVgg pair is a
// 3x3 s1 and a 1x1 s1 conv, both BN with no activation (SiLU runs after the add).
void bind_repcsp(ggml_context * w, const std::string & p, RepCspBlock & b) {
    bind_conv2d(w, p + ".conv1", b.conv1, /*stride=*/1, /*pad=*/0, CONV_ACT_SILU);
    for (int j = 0; j < ccfm_hparams::n_bottlenecks; ++j) {
        const std::string bp = p + ".bottleneck." + std::to_string(j);
        bind_conv2d(w, bp + ".conv1", b.bottleneck[j].conv1, /*stride=*/1, /*pad=*/1, CONV_ACT_NONE);
        bind_conv2d(w, bp + ".conv2", b.bottleneck[j].conv2, /*stride=*/1, /*pad=*/0, CONV_ACT_NONE);
    }
    bind_conv2d(w, p + ".conv2", b.conv2, /*stride=*/1, /*pad=*/0, CONV_ACT_SILU);
    bind_conv2d(w, p + ".conv3", b.conv3, /*stride=*/1, /*pad=*/0, CONV_ACT_SILU);
}

// One AIFI transformer encoder layer.
void bind_aifi_layer(ggml_context * w, const std::string & p, aifi_block & l) {
    l.norm1_w    = w_get(w, p + ".norm1.weight"); l.norm1_b    = w_get(w, p + ".norm1.bias");
    l.qkv_w      = w_get(w, p + ".qkv.weight");   l.qkv_b      = w_get(w, p + ".qkv.bias");
    l.proj_w     = w_get(w, p + ".proj.weight");  l.proj_b     = w_get(w, p + ".proj.bias");
    l.norm2_w    = w_get(w, p + ".norm2.weight"); l.norm2_b    = w_get(w, p + ".norm2.bias");
    l.mlp_lin1_w = w_get(w, p + ".fc1.weight");   l.mlp_lin1_b = w_get(w, p + ".fc1.bias");
    l.mlp_lin2_w = w_get(w, p + ".fc2.weight");   l.mlp_lin2_b = w_get(w, p + ".fc2.bias");
}

// One decoder layer (self-attn + MSDeformAttn cross-attn + FFN + 3 norms).
void bind_decoder_block(ggml_context * w, const std::string & p, rtdetr_decoder_block & b,
                        const rtdetr_decoder_hparams & hp) {
    b.hparams = hp;
    b.norm1_w = w_get(w, p + ".norm1.weight"); b.norm1_b = w_get(w, p + ".norm1.bias");
    b.qkv_w   = w_get(w, p + ".qkv.weight");   b.qkv_b   = w_get(w, p + ".qkv.bias");
    b.proj_w  = w_get(w, p + ".proj.weight");  b.proj_b  = w_get(w, p + ".proj.bias");
    b.cross_sampling_offsets_w  = w_get(w, p + ".cross.sampling_offsets.weight");
    b.cross_sampling_offsets_b  = w_get(w, p + ".cross.sampling_offsets.bias");
    b.cross_attention_weights_w = w_get(w, p + ".cross.attention_weights.weight");
    b.cross_attention_weights_b = w_get(w, p + ".cross.attention_weights.bias");
    b.cross_value_proj_w  = w_get(w, p + ".cross.value_proj.weight");
    b.cross_value_proj_b  = w_get(w, p + ".cross.value_proj.bias");
    b.cross_output_proj_w = w_get(w, p + ".cross.output_proj.weight");
    b.cross_output_proj_b = w_get(w, p + ".cross.output_proj.bias");
    b.norm2_w = w_get(w, p + ".norm2.weight"); b.norm2_b = w_get(w, p + ".norm2.bias");
    b.mlp_lin1_w = w_get(w, p + ".fc1.weight"); b.mlp_lin1_b = w_get(w, p + ".fc1.bias");
    b.mlp_lin2_w = w_get(w, p + ".fc2.weight"); b.mlp_lin2_b = w_get(w, p + ".fc2.bias");
    b.norm3_w = w_get(w, p + ".norm3.weight"); b.norm3_b = w_get(w, p + ".norm3.bias");
}

} // namespace

// Load all RT-DETRv2 weights from a GGUF file into `model`. `img_size` fixes the
// AIFI positional-embedding grid (feat = img_size / 32; 640 -> 20x20). Returns
// false on any I/O error or missing tensor; on success the model owns ctx_w /
// ctx_aux and is ready to feed to rtdetr_model().
bool rtdetr_model_load(const std::string & fname, rtdetr & model, int img_size = 640) {
    fprintf(stderr, "%s: loading model from '%s'\n", __func__, fname.c_str());

    struct gguf_init_params gparams = {
        /*.no_alloc =*/ false,
        /*.ctx      =*/ &model.ctx_w,
    };
    gguf_context * gguf = gguf_init_from_file(fname.c_str(), gparams);
    if (gguf == nullptr || model.ctx_w == nullptr) {
        fprintf(stderr, "%s: failed to open GGUF file '%s'\n", __func__, fname.c_str());
        return false;
    }

    ggml_context * w = model.ctx_w;

    try {
        // --- backbone: PResNet-34vd -------------------------------------------
        const int32_t * dims = model.backbone.hparams.block_dims;   // {64,128,256,512}
        const int32_t * cnts = model.backbone.hparams.block_counts; // { 3, 4, 6, 3}

        // vd stem: 3x3 s2, 3x3 s1, 3x3 s1 (all ReLU).
        bind_conv2d(w, "backbone.stem.0", model.backbone.stem[0], /*stride=*/2, /*pad=*/1, CONV_ACT_RELU);
        bind_conv2d(w, "backbone.stem.1", model.backbone.stem[1], 1, 1, CONV_ACT_RELU);
        bind_conv2d(w, "backbone.stem.2", model.backbone.stem[2], 1, 1, CONV_ACT_RELU);

        // 4 stages: stage 0 stride 1 (in 64), stages 1..3 stride 2.
        const int64_t in_ch[4]   = { 64, dims[0], dims[1], dims[2] };
        const int     strides[4] = {  1,       2,       2,       2 };
        for (int s = 0; s < 4; ++s) {
            model.backbone.stages[s].blocks.clear();
            for (int b = 0; b < cnts[s]; ++b) {
                const std::string bp = "backbone.stages." + std::to_string(s) + ".blocks." + std::to_string(b);
                const int64_t in = (b == 0) ? in_ch[s]   : dims[s];
                const int     st = (b == 0) ? strides[s] : 1;

                basic_block_layer blk;
                blk.stride         = st;
                blk.has_downsample = (b == 0); // every stage head projects (vd)
                bind_conv2d(w, bp + ".conv1", blk.conv1, /*stride=*/st, /*pad=*/1, CONV_ACT_RELU);
                bind_conv2d(w, bp + ".conv2", blk.conv2, /*stride=*/1,  /*pad=*/1, CONV_ACT_NONE);
                if (blk.has_downsample) {
                    // vd 1x1 projection (stride folded into the avg-pool), no activation.
                    bind_conv2d(w, bp + ".short", blk.downsample, /*stride=*/1, /*pad=*/0, CONV_ACT_NONE);
                }
                (void) in;
                model.backbone.stages[s].blocks.push_back(blk);
            }
        }

        // --- hybrid encoder ----------------------------------------------------
        // input_proj: per-scale 1x1 conv + BN, no activation.
        bind_conv2d(w, "encoder.input_proj.0", model.encoder.input_proj[0], 1, 0, CONV_ACT_NONE);
        bind_conv2d(w, "encoder.input_proj.1", model.encoder.input_proj[1], 1, 0, CONV_ACT_NONE);
        bind_conv2d(w, "encoder.input_proj.2", model.encoder.input_proj[2], 1, 0, CONV_ACT_NONE);

        // AIFI transformer layers (positional embedding is synthesized below).
        aifi_model & aifi = model.encoder.AIFI;
        aifi.ctx = w;
        aifi.enc_img.layers.resize(aifi.hparams.num_hidden_layers);
        for (int l = 0; l < aifi.hparams.num_hidden_layers; ++l) {
            bind_aifi_layer(w, "encoder.aifi." + std::to_string(l), aifi.enc_img.layers[l]);
        }

        // CCFM neck: per-scale lateral / downsample convs + FPN/PAN CSPRep blocks.
        for (int i = 0; i < ccfm_hparams::n_scales; ++i) {
            const std::string ip = "encoder.ccfm." + std::to_string(i);
            // lateral: 1x1 s1 SiLU; downsample: 3x3 s2 SiLU.
            bind_conv2d(w, "encoder.ccfm.lateral."    + std::to_string(i), model.encoder.CCFM.lateral[i],    1, 0, CONV_ACT_SILU);
            bind_conv2d(w, "encoder.ccfm.downsample." + std::to_string(i), model.encoder.CCFM.downsample[i], 2, 1, CONV_ACT_SILU);
            bind_repcsp(w,   "encoder.ccfm.fpn."         + std::to_string(i), model.encoder.CCFM.fpn[i]);
            bind_repcsp(w,   "encoder.ccfm.pan."         + std::to_string(i), model.encoder.CCFM.pan[i]);
        }

        // --- decoder -----------------------------------------------------------
        rtdetr_decoder & dec = model.decoder;
        const rtdetr_decoder_hparams & hp = dec.hparams;

        // input_proj: 1x1 conv + BN, no activation.
        for (int i = 0; i < 3; ++i)
            bind_conv2d(w, "decoder.input_proj." + std::to_string(i), dec.input_proj[i], /*stride=*/1, /*pad=*/0, CONV_ACT_NONE);

        // enc_output : Linear + LayerNorm
        dec.enc_output.l_w    = w_get(w, "decoder.enc_output.linear.weight");
        dec.enc_output.l_b    = w_get(w, "decoder.enc_output.linear.bias");
        dec.enc_output.norm_w = w_get(w, "decoder.enc_output.norm.weight");
        dec.enc_output.norm_b = w_get(w, "decoder.enc_output.norm.bias");

        bind_mlp3(w, "decoder.enc_bbox_head", dec.enc_bbox_head);
        dec.enc_scoure_head.w = w_get(w, "decoder.enc_score_head.weight");
        dec.enc_scoure_head.b = w_get(w, "decoder.enc_score_head.bias");

        for (int l = 0; l < hp.num_decoder_layers; ++l)
            bind_decoder_block(w, "decoder.layers." + std::to_string(l), dec.blocks[l], hp);

        // query_pos_head : MLP(4 -> 2*hidden -> hidden), shared across layers.
        dec.quary_pos_head.l0_w = w_get(w, "decoder.query_pos_head.0.weight");
        dec.quary_pos_head.l0_b = w_get(w, "decoder.query_pos_head.0.bias");
        dec.quary_pos_head.l1_w = w_get(w, "decoder.query_pos_head.1.weight");
        dec.quary_pos_head.l1_b = w_get(w, "decoder.query_pos_head.1.bias");

        for (int l = 0; l < hp.num_decoder_layers; ++l)
            bind_mlp3(w, "decoder.bbox_head." + std::to_string(l), dec.bbox_head[l]);
        dec.class_head.w = w_get(w, "decoder.class_head.weight");
        dec.class_head.b = w_get(w, "decoder.class_head.bias");

    } catch (const std::exception & e) {
        fprintf(stderr, "%s: %s\n", __func__, e.what());
        gguf_free(gguf);
        ggml_free(model.ctx_w);
        model.ctx_w = nullptr;
        return false;
    }

    // AIFI 2D sin-cos positional embedding: not stored in the checkpoint, so
    // synthesize it for the fixed feature grid (feat = img_size / 32).
    {
        const int   feat   = img_size / 32;
        const int   hidden = model.encoder.AIFI.hparams.hidden_size;
        const size_t aux_sz = (size_t) hidden * feat * feat * sizeof(float)
                            + 2 * ggml_tensor_overhead() + 1024;
        struct ggml_init_params ap = { aux_sz, nullptr, /*no_alloc=*/false };
        model.ctx_aux = ggml_init(ap);
        ggml_tensor * pe = ggml_new_tensor_2d(model.ctx_aux, GGML_TYPE_F32, hidden, (int64_t) feat * feat);
        fill_pos_embed(pe, hidden, feat, feat);
        model.encoder.AIFI.enc_img.pe = pe;
    }

    const int n_tensors = (int) gguf_get_n_tensors(gguf);
    gguf_free(gguf); // tensor data lives in model.ctx_w, which we keep
    fprintf(stderr, "%s: loaded %d tensors\n", __func__, n_tensors);
    return true;
}

// Release the contexts a successful rtdetr_model_load() allocated.
void rtdetr_model_free(rtdetr & model) {
    if (model.ctx_aux) { ggml_free(model.ctx_aux); model.ctx_aux = nullptr; }
    if (model.ctx_w)   { ggml_free(model.ctx_w);   model.ctx_w   = nullptr; }
}

// Full RT-DETRv2 forward pass: a preprocessed image tensor [W,H,3,N] runs
// through the ResNet-vd backbone, the hybrid (AIFI + CCFM) encoder, and the
// transformer decoder, producing per-query class logits and boxes.
decoder_output rtdetr_model(ggml_context * ctx, ggml_tensor * input, rtdetr & model) {

    // backbone -> C3/C4/C5 (strides 8/16/32)
    resnet_outputs feats = apply_resnet(ctx, input, model.backbone);

    // hybrid encoder: input_proj -> AIFI on p5 -> CCFM neck
    hybrid_encoder_outputs enc = apply_hybrid_encoder(ctx, &feats, model.encoder);

    // decoder: query selection + decoder layers -> logits / boxes
    return apply_decoder(ctx, enc, model.decoder);
}

// ===========================================================================
// Detection post-processing + drawing + CLI driver
// ===========================================================================

static const char * COCO_CLASSES[80] = {
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
    "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
    "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack",
    "umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball",
    "kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket",
    "bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
    "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair",
    "couch","potted plant","bed","dining table","toilet","tv","laptop","mouse",
    "remote","keyboard","cell phone","microwave","oven","toaster","sink","refrigerator",
    "book","clock","vase","scissors","teddy bear","hair drier","toothbrush"
};

struct detection {
    int   cls;
    float score;
    float x1, y1, x2, y2; // pixel coords in the original image
};

// Draw a `t`-pixel-thick rectangle border on an RGB uint8 image.
static void draw_rect(image_u8 & img, int x1, int y1, int x2, int y2,
                      uint8_t r, uint8_t g, uint8_t b, int t = 3) {
    x1 = std::max(0, std::min(img.nx - 1, x1));
    x2 = std::max(0, std::min(img.nx - 1, x2));
    y1 = std::max(0, std::min(img.ny - 1, y1));
    y2 = std::max(0, std::min(img.ny - 1, y2));
    auto px = [&](int x, int y) {
        if (x < 0 || y < 0 || x >= img.nx || y >= img.ny) return;
        uint8_t * p = &img.data[3 * (y * img.nx + x)];
        p[0] = r; p[1] = g; p[2] = b;
    };
    for (int k = 0; k < t; ++k) {
        for (int x = x1; x <= x2; ++x) { px(x, y1 + k); px(x, y2 - k); }
        for (int y = y1; y <= y2; ++y) { px(x1 + k, y); px(x2 - k, y); }
    }
}

// RT-DETR post-process: per-query best class via sigmoid, threshold, and map the
// normalized cxcywh box back to the original image size (plain square resize, so
// normalized coords scale directly by the original width/height).
static std::vector<detection> postprocess(
        const ggml_tensor * logits, const ggml_tensor * boxes,
        int orig_w, int orig_h, float thr) {
    const int nc = (int) logits->ne[0]; // 80
    const int nq = (int) logits->ne[1]; // 300
    const float * lg = (const float *) logits->data;
    const float * bx = (const float *) boxes->data;

    std::vector<detection> dets;
    for (int q = 0; q < nq; ++q) {
        int   best = 0;
        float bestl = lg[q * nc];
        for (int c = 1; c < nc; ++c)
            if (lg[q * nc + c] > bestl) { bestl = lg[q * nc + c]; best = c; }
        const float score = 1.0f / (1.0f + std::exp(-bestl));
        if (score < thr) continue;

        const float cx = bx[q * 4 + 0], cy = bx[q * 4 + 1];
        const float w  = bx[q * 4 + 2], h  = bx[q * 4 + 3];
        detection d;
        d.cls   = best;
        d.score = score;
        d.x1 = (cx - 0.5f * w) * orig_w;
        d.y1 = (cy - 0.5f * h) * orig_h;
        d.x2 = (cx + 0.5f * w) * orig_w;
        d.y2 = (cy + 0.5f * h) * orig_h;
        dets.push_back(d);
    }
    std::sort(dets.begin(), dets.end(),
              [](const detection & a, const detection & b) { return a.score > b.score; });
    return dets;
}

int main(int argc, char ** argv) {
    std::string model_path = "rtdetrv2_r34vd.gguf";
    std::string inp_path   = "panda.jpg";
    std::string out_path   = "panda_out.png";
    float thr = 0.5f;
    int n_threads = std::max(1u, std::thread::hardware_concurrency());

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if      (a == "-m" && i + 1 < argc) model_path = argv[++i];
        else if (a == "-i" && i + 1 < argc) inp_path   = argv[++i];
        else if (a == "-o" && i + 1 < argc) out_path   = argv[++i];
        else if (a == "-t" && i + 1 < argc) thr        = std::stof(argv[++i]);
        else if (a == "-n" && i + 1 < argc) n_threads  = std::stoi(argv[++i]);
        else { fprintf(stderr, "usage: %s [-m model.gguf] [-i in.jpg] [-o out.png] [-t thr] [-n threads]\n", argv[0]); return 1; }
    }

    // 1. load weights
    rtdetr model;
    const int img_size = model.hparams.input_size;
    if (!rtdetr_model_load(model_path, model, img_size)) {
        fprintf(stderr, "failed to load model '%s'\n", model_path.c_str());
        return 1;
    }

    // 2. load + preprocess image
    image_u8 img;
    if (!load_image_from_file(inp_path, img)) return 1;
    fprintf(stderr, "input image: %dx%d\n", img.nx, img.ny);

    std::vector<float> inp_data;
    rtdetr_preprocess(img, img_size, inp_data);

    // 3. build the forward graph (weights live in model.ctx_w).
    //
    // The compute context is created with no_alloc=true so it only holds the
    // tensor structs and the graph itself -- no tensor *data*. We then let
    // ggml_gallocr work out and reserve exactly the buffer the graph needs,
    // reusing memory across ops, instead of guessing a fixed mem_size.
    const size_t graph_size = 1 << 17;
    const size_t meta_size  = ggml_tensor_overhead() * graph_size
                            + ggml_graph_overhead_custom(graph_size, /*grads=*/false);

    struct ggml_init_params cparams = {
        /*.mem_size   =*/ meta_size,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(cparams);

    ggml_tensor * input = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, img_size, img_size, 3, 1);
    ggml_set_name(input, "input");
    ggml_set_input(input);   // keep the input pinned so we can fill it post-alloc

    // 4. forward
    fprintf(stderr, "running forward pass (%d threads)...\n", n_threads);

    decoder_output out = rtdetr_model(ctx, input, model);

    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, graph_size, /*grads=*/false);
    ggml_build_forward_expand(gf, out.pred_logits);
    ggml_build_forward_expand(gf, out.pred_boxes);

    // allocate exactly the memory this graph needs (reuses buffers across ops).
    // reserve first so the initial alloc_graph doesn't trigger a noisy realloc.
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    ggml_gallocr_reserve(alloc, gf);
    ggml_gallocr_alloc_graph(alloc, gf);
    fprintf(stderr, "compute buffer 1: %.2f MB\n",
            ggml_gallocr_get_buffer_size(alloc, 0) / 1024.0 / 1024.0);

    // input->data is valid only after the allocation above -- fill it now
    memcpy(input->data, inp_data.data(), ggml_nbytes(input));

    const auto t_fwd_start = std::chrono::high_resolution_clock::now();
    ggml_graph_compute_with_ctx(ctx, gf, n_threads);
    const auto t_fwd_end = std::chrono::high_resolution_clock::now();
    const double fwd_ms = std::chrono::duration<double, std::milli>(t_fwd_end - t_fwd_start).count();
    fprintf(stderr, "forward pass took %.2f ms\n", fwd_ms);

    // 5. post-process + draw
    std::vector<detection> dets = postprocess(out.pred_logits, out.pred_boxes, img.nx, img.ny, thr);
    fprintf(stderr, "detections (score >= %.2f): %zu\n", thr, dets.size());
    for (const auto & d : dets) {
        printf("  %-14s %.3f  [%.0f, %.0f, %.0f, %.0f]\n",
               COCO_CLASSES[d.cls], d.score, d.x1, d.y1, d.x2, d.y2);
        draw_rect(img, (int) d.x1, (int) d.y1, (int) d.x2, (int) d.y2, 255, 0, 0, 3);
    }

    if (!stbi_write_png(out_path.c_str(), img.nx, img.ny, 3, img.data.data(), img.nx * 3)) {
        fprintf(stderr, "failed to write '%s'\n", out_path.c_str());
        return 1;
    }
    fprintf(stderr, "wrote annotated image: %s\n", out_path.c_str());

    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    rtdetr_model_free(model);
    return 0;
}
