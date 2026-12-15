#!/usr/bin/env python3
"""Convert an official RT-DETRv2 (lyuwenyu/rtdetrv2_pytorch) R34vd checkpoint
to the GGUF tensor layout expected by this repo's C++ loader (src/rtdetr.cpp).

The PyTorch state_dict and the C++ loader use different module names, so this
script renames every tensor the loader asks for and pulls it from the source
checkpoint. Tensors are written as F32 in PyTorch axis order; gguf stores the
dims reversed, so a conv weight (Cout,Cin,KH,KW) is read back by ggml as
ne=[KW,KH,Cin,Cout] -- exactly what ggml_conv_2d wants (see src/common.h).

Usage:
    python convert_rtdetrv2_to_gguf.py INPUT.pth [-o OUTPUT.gguf]
"""

import argparse
import sys

import numpy as np
import torch
import gguf

# PResNet-34vd: blocks per stage (C2..C5).
BLOCK_COUNTS = [3, 4, 6, 3]
NUM_DECODER_LAYERS = 4
NUM_AIFI_LAYERS = 1


def unwrap(ck):
    """Drill down to the raw state_dict (the checkpoint nests it under ema/module)."""
    sd = ck
    for k in ("ema", "model", "state_dict", "module"):
        if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict):
            sd = sd[k]
    if isinstance(sd, dict) and "module" in sd and isinstance(sd["module"], dict):
        sd = sd["module"]
    return sd


class Mapper:
    def __init__(self, sd):
        self.sd = sd
        self.out = {}          # target_name -> np.ndarray (f32)
        self.used = set()      # source keys consumed

    def get(self, src):
        if src not in self.sd:
            raise KeyError(f"missing source tensor '{src}'")
        self.used.add(src)
        t = self.sd[src]
        return np.ascontiguousarray(t.detach().to(torch.float32).cpu().numpy())

    def put(self, tgt, src):
        self.out[tgt] = self.get(src)

    # conv + BN block: target "<p>.weight" + "<p>.bn.{weight,bias,running_mean,
    # running_var}" <- source ConvNormLayer "<s>.conv.weight" + "<s>.norm.*".
    def cn(self, tgt, src):
        self.put(f"{tgt}.weight", f"{src}.conv.weight")
        for a, b in (("bn.weight", "norm.weight"), ("bn.bias", "norm.bias"),
                     ("bn.running_mean", "norm.running_mean"),
                     ("bn.running_var", "norm.running_var")):
            self.put(f"{tgt}.{a}", f"{src}.{b}")

    # plain weight (+ bias) pair, e.g. Linear / LayerNorm.
    def lin(self, tgt, src, bias=True):
        self.put(f"{tgt}.weight", f"{src}.weight")
        if bias:
            self.put(f"{tgt}.bias", f"{src}.bias")

    # 3-layer MLP head: target "<p>.{0,1,2}.{weight,bias}" <- source
    # "<s>.layers.{0,1,2}.{weight,bias}".
    def mlp3(self, tgt, src):
        for i in range(3):
            self.lin(f"{tgt}.{i}", f"{src}.layers.{i}")

    # CSPRepLayer: conv1/conv2/conv3 + n_bottlenecks RepVgg pairs (conv1/conv2).
    # C++ uses "bottleneck" (singular); source uses "bottlenecks".
    def repcsp(self, tgt, src):
        self.cn(f"{tgt}.conv1", f"{src}.conv1")
        for j in range(3):
            self.cn(f"{tgt}.bottleneck.{j}.conv1", f"{src}.bottlenecks.{j}.conv1")
            self.cn(f"{tgt}.bottleneck.{j}.conv2", f"{src}.bottlenecks.{j}.conv2")
        self.cn(f"{tgt}.conv2", f"{src}.conv2")
        self.cn(f"{tgt}.conv3", f"{src}.conv3")


def build(sd):
    m = Mapper(sd)

    # ---- backbone: PResNet-34vd -------------------------------------------
    # vd stem: conv1_1/1_2/1_3 -> stem.0/1/2
    for i in range(3):
        m.cn(f"backbone.stem.{i}", f"backbone.conv1.conv1_{i + 1}")

    for s, n in enumerate(BLOCK_COUNTS):
        for b in range(n):
            tp = f"backbone.stages.{s}.blocks.{b}"
            sp = f"backbone.res_layers.{s}.blocks.{b}"
            m.cn(f"{tp}.conv1", f"{sp}.branch2a")
            m.cn(f"{tp}.conv2", f"{sp}.branch2b")
            if b == 0:  # every stage head has a (vd) projection shortcut
                # stage 0 (is_first): short is a ConvNormLayer directly.
                # stages 1..3: short = Sequential(AvgPool, ConvNormLayer named "conv").
                short_src = f"{sp}.short" if s == 0 else f"{sp}.short.conv"
                m.cn(f"{tp}.short", short_src)

    # ---- hybrid encoder ---------------------------------------------------
    for i in range(3):
        m.cn(f"encoder.input_proj.{i}", f"encoder.input_proj.{i}")

    # AIFI transformer layer(s): source nn.TransformerEncoderLayer naming.
    for l in range(NUM_AIFI_LAYERS):
        tp = f"encoder.aifi.{l}"
        sp = f"encoder.encoder.0.layers.{l}"
        m.put(f"{tp}.qkv.weight", f"{sp}.self_attn.in_proj_weight")
        m.put(f"{tp}.qkv.bias",   f"{sp}.self_attn.in_proj_bias")
        m.lin(f"{tp}.proj",  f"{sp}.self_attn.out_proj")
        m.lin(f"{tp}.norm1", f"{sp}.norm1")
        m.lin(f"{tp}.norm2", f"{sp}.norm2")
        m.lin(f"{tp}.fc1",   f"{sp}.linear1")
        m.lin(f"{tp}.fc2",   f"{sp}.linear2")

    # CCFM neck: 2 fusion steps per direction.
    for i in range(2):
        m.cn(f"encoder.ccfm.lateral.{i}",    f"encoder.lateral_convs.{i}")
        m.cn(f"encoder.ccfm.downsample.{i}", f"encoder.downsample_convs.{i}")
        m.repcsp(f"encoder.ccfm.fpn.{i}", f"encoder.fpn_blocks.{i}")
        m.repcsp(f"encoder.ccfm.pan.{i}", f"encoder.pan_blocks.{i}")

    # ---- decoder ----------------------------------------------------------
    for i in range(3):
        m.cn(f"decoder.input_proj.{i}", f"decoder.input_proj.{i}")

    # enc_output: source names the Linear "proj"; the loader calls it "linear".
    m.lin("decoder.enc_output.linear", "decoder.enc_output.proj")
    m.lin("decoder.enc_output.norm",   "decoder.enc_output.norm")
    m.mlp3("decoder.enc_bbox_head", "decoder.enc_bbox_head")
    m.lin("decoder.enc_score_head", "decoder.enc_score_head")

    for l in range(NUM_DECODER_LAYERS):
        tp = f"decoder.layers.{l}"
        sp = f"decoder.decoder.layers.{l}"
        m.lin(f"{tp}.norm1", f"{sp}.norm1")
        m.put(f"{tp}.qkv.weight", f"{sp}.self_attn.in_proj_weight")
        m.put(f"{tp}.qkv.bias",   f"{sp}.self_attn.in_proj_bias")
        m.lin(f"{tp}.proj", f"{sp}.self_attn.out_proj")
        m.lin(f"{tp}.cross.sampling_offsets",  f"{sp}.cross_attn.sampling_offsets")
        m.lin(f"{tp}.cross.attention_weights", f"{sp}.cross_attn.attention_weights")
        m.lin(f"{tp}.cross.value_proj",        f"{sp}.cross_attn.value_proj")
        m.lin(f"{tp}.cross.output_proj",       f"{sp}.cross_attn.output_proj")
        m.lin(f"{tp}.norm2", f"{sp}.norm2")
        m.lin(f"{tp}.fc1",   f"{sp}.linear1")
        m.lin(f"{tp}.fc2",   f"{sp}.linear2")
        m.lin(f"{tp}.norm3", f"{sp}.norm3")

    # query_pos_head MLP(4 -> 2*hidden -> hidden), shared across layers (2 layers).
    for i in range(2):
        m.lin(f"decoder.query_pos_head.{i}", f"decoder.query_pos_head.layers.{i}")

    # per-layer bbox refinement heads.
    for l in range(NUM_DECODER_LAYERS):
        m.mlp3(f"decoder.bbox_head.{l}", f"decoder.dec_bbox_head.{l}")

    # The C++ decoder applies a single class head to the final layer's output,
    # so map it from the last per-layer score head.
    m.lin("decoder.class_head", f"decoder.dec_score_head.{NUM_DECODER_LAYERS - 1}")

    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="RT-DETRv2 .pth checkpoint")
    ap.add_argument("-o", "--output", default=None,
                    help="output .gguf path (default: input with .gguf suffix)")
    args = ap.parse_args()

    out_path = args.output or (args.input.rsplit(".", 1)[0] + ".gguf")

    print(f"loading checkpoint: {args.input}")
    ck = torch.load(args.input, map_location="cpu")
    sd = unwrap(ck)
    print(f"source state_dict: {len(sd)} tensors")

    m = build(sd)
    print(f"mapped {len(m.out)} tensors -> {out_path}")

    # Report any source weights we did not consume (skip the harmless ones:
    # num_batches_tracked counters, training-only buffers).
    ignore = ("num_batches_tracked", "anchors", "valid_mask",
              "denoising_class_embed", "num_points_scale")
    leftover = [k for k in sd
                if k not in m.used
                and isinstance(sd[k], torch.Tensor)
                and not any(g in k for g in ignore)]
    if leftover:
        print(f"WARNING: {len(leftover)} source weights were not mapped:")
        for k in leftover[:40]:
            print("   ", k, tuple(sd[k].shape))

    writer = gguf.GGUFWriter(out_path, "rtdetr")
    for name, arr in m.out.items():
        writer.add_tensor(name, arr)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"done: wrote {len(m.out)} F32 tensors")


if __name__ == "__main__":
    sys.exit(main())
