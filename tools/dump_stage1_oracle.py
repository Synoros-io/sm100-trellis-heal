#!/usr/bin/env python3
# SPDX-License-Identifier: FSL-1.1-ALv2
"""Offline PyTorch numerical oracle generator for SM100 Engine Stage 1 Parity Gate.

STRICTLY OFFLINE VERIFICATION (NOT runtime). Uses pinned `reference/model.py`,
`reference/expert_formats.py`, `heal/trellis.py`, `heal/turboquant_kv.py`, and real
pinned checkpoint slices from `Inkling-2-Mini` & `export_v945_refit_v2` to emit a
single compact safetensors fixture (~35 MB) that `sm100_stage1 --oracle` loads via
pure-C++ `safetensors.hpp` on 1x B200 to prove exact numerical parity across every kernel.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

TRELLIS_ROOT = Path(__file__).resolve().parents[2]
if str(TRELLIS_ROOT) not in sys.path:
    sys.path.insert(0, str(TRELLIS_ROOT))

from cut import trellis as cut_trellis  # noqa: E402
from heal.turboquant_kv import make_rht_signs, turboquant_mse_ref  # noqa: E402
from reference import expert_formats  # noqa: E402


def _softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


def _unweighted_rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)


def _l2_clip(heads: torch.Tensor, threshold: float, eps: float = 1e-6) -> torch.Tensor:
    norm = torch.linalg.vector_norm(heads, dim=-1, keepdim=True)
    return heads * (threshold / (norm + eps)).clamp(max=1.0)


def _log_scale(pos: torch.Tensor, floor: float = 8192.0, alpha: float = 0.1) -> torch.Tensor:
    ratio = ((pos + 1).float() / floor).clamp(min=1.0)
    return 1.0 + alpha * torch.log(ratio)


def build_block_oracles(out: dict[str, torch.Tensor], g: torch.Generator) -> None:
    T = 128
    H = 2304
    S = 5
    Q = 3

    # 1. DepthMix (S=5, Q=3)
    srcs = [torch.randn((T, H), generator=g, dtype=torch.float32).bfloat16() * 0.5 for _ in range(S)]
    queries = (torch.randn((Q, H), generator=g, dtype=torch.float32) * 0.25).requires_grad_(True)
    dout = torch.randn((Q, T, H), generator=g, dtype=torch.float32).bfloat16() * 0.3

    src_vars = [s.float().detach().requires_grad_(True) for s in srcs]
    normed = _unweighted_rms(torch.stack(src_vars, dim=1))
    sc = torch.einsum("qd,psd->pqs", queries, normed) * (H ** -0.5)
    w = torch.softmax(sc, dim=-1)
    y = torch.einsum("pqs,psd->qpd", w, normed)
    (y * dout.float()).sum().backward()

    out["dm.queries"] = queries.detach().contiguous()
    out["dm.srcs"] = torch.stack(srcs, dim=0).contiguous()  # [S, T, H] BF16
    out["dm.dout"] = dout.contiguous()
    out["dm.y"] = y.detach().bfloat16().contiguous()
    out["dm.dq"] = queries.grad.detach().float().contiguous()
    out["dm.dsrcs"] = torch.stack([sv.grad.detach().bfloat16() for sv in src_vars], dim=0).contiguous()

    # 2. MessageGate + RMSNorm
    x = torch.randn((T, H), generator=g, dtype=torch.float32).bfloat16() * 0.5
    msg = torch.randn((T, H), generator=g, dtype=torch.float32).bfloat16() * 0.5
    w_down = (torch.randn((64, 2 * H), generator=g, dtype=torch.float32) * 0.04).bfloat16()
    w_fg = (torch.randn((2 * H, 64), generator=g, dtype=torch.float32) * 0.04).bfloat16()
    norm_w = (torch.randn((H,), generator=g, dtype=torch.float32) * 0.2 + 1.0)
    mg_dout = torch.randn((T, H), generator=g, dtype=torch.float32).bfloat16() * 0.3

    xv = x.float().detach().requires_grad_(True)
    mv = msg.float().detach().requires_grad_(True)
    wdv = w_down.float().detach().requires_grad_(True)
    wfgv = w_fg.float().detach().requires_grad_(True)
    both = torch.cat([_unweighted_rms(xv), _unweighted_rms(mv)], dim=-1)
    lr = both @ wdv.T
    fg_pre = lr @ wfgv.T
    fg = torch.tanh(fg_pre[:, :H])
    gg = torch.tanh(fg_pre[:, H:])
    y_raw = (1.0 - fg) * xv + gg * mv
    y_norm = _unweighted_rms(y_raw) * norm_w
    (y_norm * mg_dout.float()).sum().backward()

    out["mg.x"] = x.contiguous()
    out["mg.msg"] = msg.contiguous()
    out["mg.w_down"] = w_down.contiguous()
    out["mg.w_fg"] = w_fg.contiguous()
    out["mg.norm_w"] = norm_w.contiguous()
    out["mg.dout"] = mg_dout.contiguous()
    out["mg.y"] = y_norm.detach().bfloat16().contiguous()
    out["mg.dx"] = xv.grad.detach().bfloat16().contiguous()
    out["mg.dmsg"] = mv.grad.detach().bfloat16().contiguous()
    out["mg.dw_down"] = wdv.grad.detach().float().contiguous()
    out["mg.dw_fg"] = wfgv.grad.detach().float().contiguous()

    # 3. ShortConv (doc-isolated, 2 docs of length 53 + 75 = 128)
    pos = torch.cat([torch.arange(53, dtype=torch.int32), torch.arange(75, dtype=torch.int32)])
    sc_x = torch.randn((T, H), generator=g, dtype=torch.float32).bfloat16() * 0.5
    sc_w = (torch.randn((H, 4), generator=g, dtype=torch.float32) * 0.2)
    sc_res = torch.randn((T, H), generator=g, dtype=torch.float32).bfloat16() * 0.3
    sc_dout = torch.randn((T, H), generator=g, dtype=torch.float32).bfloat16() * 0.3

    sxv = sc_x.float().detach().requires_grad_(True)
    swv = sc_w.float().detach().requires_grad_(True)
    acc = sxv * (swv[:, 3] + 1.0)
    for lag, tap in ((1, 2), (2, 1), (3, 0)):
        shifted = torch.zeros_like(sxv)
        shifted[lag:] = sxv[:-lag]
        valid = (pos >= lag).unsqueeze(-1)
        acc = acc + torch.where(valid, shifted * swv[:, tap], torch.zeros_like(shifted))
    sc_y = acc / math.sqrt(5.0) + sc_res.float()
    (sc_y * sc_dout.float()).sum().backward()

    out["sc.pos"] = pos.contiguous()
    out["sc.x"] = sc_x.contiguous()
    out["sc.w"] = sc_w.contiguous()
    out["sc.res"] = sc_res.contiguous()
    out["sc.dout"] = sc_dout.contiguous()
    out["sc.y"] = sc_y.detach().bfloat16().contiguous()
    out["sc.dx"] = sxv.grad.detach().bfloat16().contiguous()
    out["sc.dw"] = swv.grad.detach().float().contiguous()

    # 4. DynamicConv (KV=1024 = 8x128, flip(-1) lag order, doc-isolated)
    KV = 1024
    dc_x = torch.randn((T, KV), generator=g, dtype=torch.float32).bfloat16() * 0.5
    dc_dyn = torch.randn((T, 8, 4), generator=g, dtype=torch.float32).bfloat16() * 0.2
    dc_sw = torch.randn((KV, 4), generator=g, dtype=torch.float32) * 0.2
    dc_dout = torch.randn((T, KV), generator=g, dtype=torch.float32).bfloat16() * 0.3

    dxv = dc_x.float().detach().requires_grad_(True)
    ddv = dc_dyn.float().detach().requires_grad_(True)
    dsv = dc_sw.float().detach().requires_grad_(True)
    tw = dsv.view(1, 8, 128, 4) + ddv.view(T, 8, 1, 4)
    x_h = dxv.view(T, 8, 128)
    dc_acc = x_h * (tw[..., 0] + 1.0)
    for lag in (1, 2, 3):
        shifted = torch.zeros_like(x_h)
        shifted[lag:] = x_h[:-lag]
        valid = (pos >= lag).view(T, 1, 1)
        dc_acc = dc_acc + torch.where(valid, shifted * tw[..., lag], torch.zeros_like(shifted))
    dc_y = (dc_acc / 3.0).reshape(T, KV)
    (dc_y * dc_dout.float()).sum().backward()

    out["dc.x"] = dc_x.contiguous()
    out["dc.dyn_w"] = dc_dyn.contiguous()
    out["dc.static_w"] = dc_sw.contiguous()
    out["dc.dout"] = dc_dout.contiguous()
    out["dc.y"] = dc_y.detach().bfloat16().contiguous()
    out["dc.dx"] = dxv.grad.detach().bfloat16().contiguous()
    out["dc.ddyn_w"] = ddv.grad.detach().bfloat16().contiguous()
    out["dc.dstatic_w"] = dsv.grad.detach().float().contiguous()

    # 5. TurboQuant KV STE (K4 & V3 with prefix_keep=8)
    signs = make_rht_signs(1, 128, seed=20261201)[0]
    tq_in = torch.randn((T, 8, 128), generator=g, dtype=torch.float32).bfloat16() * 0.7
    tq_k4 = turboquant_mse_ref(tq_in, signs, 4.0, conv_positions_i32=pos, prefix_keep=8)
    tq_v3 = turboquant_mse_ref(tq_in, signs, 3.0, conv_positions_i32=pos, prefix_keep=8)
    out["tq.signs"] = signs.contiguous()
    out["tq.in"] = tq_in.contiguous()
    out["tq.k4"] = tq_k4.contiguous()
    out["tq.v3"] = tq_v3.contiguous()

    # 6. L2-Clip + Global LogScaling (24 heads x 128 dims, exact Inkling-2-Mini constants)
    lc_x = torch.randn((T, 24, 128), generator=g, dtype=torch.float32).bfloat16() * 3.0
    lc_sc = torch.randn((24, 128), generator=g, dtype=torch.float32) * 0.2 + 1.0
    lc_dout = torch.randn((T, 24, 128), generator=g, dtype=torch.float32).bfloat16() * 0.3
    lc_pos = torch.arange(T, dtype=torch.int32) * 256
    lxv = lc_x.float().detach().requires_grad_(True)
    tau = _log_scale(lc_pos).view(T, 1, 1)
    ly = _l2_clip(lxv * lc_sc, 22.627416997969522, eps=1e-6) * tau
    (ly * lc_dout.float()).sum().backward()
    out["lc.x"] = lc_x.contiguous()
    out["lc.scale"] = lc_sc.contiguous()
    out["lc.pos"] = lc_pos.contiguous()
    out["lc.dout"] = lc_dout.contiguous()
    out["lc.y"] = ly.detach().bfloat16().contiguous()
    out["lc.dx"] = lxv.grad.detach().bfloat16().contiguous()


def build_attn_oracle(out: dict[str, torch.Tensor], g: torch.Generator) -> None:
    """Exact FP32 PyTorch oracle for Relative-Bias + Per-Token Sink FMHA (sliding, global, CP=2)."""
    def run_case(tag: str, doc_lens: list[int], window: int, q_base: int) -> None:
        tk = sum(doc_lens)
        tq = tk - q_base
        nq, nkv, hd, rd, ext = 24, 8, 128, 16, 1024
        cu = [0]
        for dl in doc_lens:
            cu.append(cu[-1] + dl)

        q = (torch.randn((tq, nq, hd), generator=g, dtype=torch.float32) * 0.35).bfloat16()
        k = (torch.randn((tk, nkv, hd), generator=g, dtype=torch.float32) * 0.35).bfloat16()
        v = (torch.randn((tk, nkv, hd), generator=g, dtype=torch.float32) * 0.35).bfloat16()
        rel = (torch.randn((tq, nq, rd), generator=g, dtype=torch.float32) * 0.35).bfloat16()
        rp = (torch.randn((rd, ext), generator=g, dtype=torch.float32) * 0.25).bfloat16()
        sink = (torch.randn((tq, nq), generator=g, dtype=torch.float32) * 0.6).bfloat16()
        dout = (torch.randn((tq, nq, hd), generator=g, dtype=torch.float32) * 0.3).bfloat16()

        qv = q.float().detach().requires_grad_(True)
        kv = k.float().detach().requires_grad_(True)
        vv = v.float().detach().requires_grad_(True)
        rv = rel.float().detach().requires_grad_(True)
        sv = sink.float().detach().requires_grad_(True)
        rpf = rp.float()

        out_chunks = []
        lse_chunks = []
        # Map each query i in [0, tq) at global pos (q_base + i) into its document
        for d in range(len(doc_lens)):
            ds, de = cu[d], cu[d + 1]
            # Query tokens in this doc: global idx in [max(ds, q_base), de)
            qs_g = max(ds, q_base)
            if qs_g >= de:
                continue
            qs = qs_g - q_base
            qe = de - q_base
            qd = qv[qs:qe]  # [dq, nq, hd]
            kd = kv[ds:de].repeat_interleave(nq // nkv, dim=1)  # [dk, nq, hd]
            vd = vv[ds:de].repeat_interleave(nq // nkv, dim=1)
            rd_q = rv[qs:qe]
            sd_q = sv[qs:qe]

            sc = torch.einsum("qhd,khd->hqk", qd, kd) * (hd ** -0.5)
            qpos = torch.arange(qs_g - ds, de - ds)
            kpos = torch.arange(de - ds)
            dist = qpos[:, None] - kpos[None, :]
            btbl = torch.einsum("qhr,re->hqe", rd_q, rpf)
            gidx = dist.clamp(0, ext - 1).expand(nq, -1, -1)
            rb = btbl.gather(-1, gidx).masked_fill((dist < 0) | (dist >= ext), 0.0)
            sc = sc + rb
            vis = dist >= 0
            if window > 0:
                vis = vis & (dist < window)
            sc = sc.masked_fill(~vis, float("-inf"))
            with_sink = torch.cat([sc, sd_q.T[:, :, None]], dim=-1)
            lse_tot = torch.logsumexp(with_sink, dim=-1).T  # [dq, nq]
            probs = torch.softmax(with_sink, dim=-1)[..., :-1]
            od = torch.einsum("hqk,khd->qhd", probs, vd)
            out_chunks.append(od)
            lse_chunks.append(lse_tot)

        y = torch.cat(out_chunks, dim=0)
        lse = torch.cat(lse_chunks, dim=0)
        (y * dout.float()).sum().backward()

        out[f"attn.{tag}.cu"] = torch.tensor(cu, dtype=torch.int32)
        out[f"attn.{tag}.meta"] = torch.tensor([window, q_base, max(doc_lens)], dtype=torch.int32)
        out[f"attn.{tag}.q"] = q.contiguous()
        out[f"attn.{tag}.k"] = k.contiguous()
        out[f"attn.{tag}.v"] = v.contiguous()
        out[f"attn.{tag}.rel"] = rel.contiguous()
        out[f"attn.{tag}.rp"] = rp.contiguous()
        out[f"attn.{tag}.sink"] = sink.contiguous()
        out[f"attn.{tag}.dout"] = dout.contiguous()
        out[f"attn.{tag}.out"] = y.detach().bfloat16().contiguous()
        out[f"attn.{tag}.lse"] = lse.detach().float().contiguous()
        out[f"attn.{tag}.dq"] = qv.grad.detach().bfloat16().contiguous()
        out[f"attn.{tag}.dk"] = kv.grad.detach().bfloat16().contiguous()
        out[f"attn.{tag}.dv"] = vv.grad.detach().bfloat16().contiguous()
        out[f"attn.{tag}.drel"] = rv.grad.detach().bfloat16().contiguous()
        out[f"attn.{tag}.dsink"] = sv.grad.detach().bfloat16().contiguous()

    # Case 1: Sliding W=1024 on 3 ragged docs (130 + 1100 + 90 = 1320)
    run_case("slide", [130, 1100, 90], 1024, 0)
    # Case 2: Global W=0 on 2 ragged docs spanning > 1024 (tests BOTH near bias tiles AND far skip tiles!)
    run_case("glob", [1200, 180], 0, 0)
    # Case 3: CP=2 single doc of 1280 with q_base=379 (non-multiple-of-64 offset!)
    run_case("cp2", [1280], 0, 379)


def build_trellis_oracle(out: dict[str, torch.Tensor], fit_dir: Path) -> None:
    """Exact Box-12 Trellis decode oracle on real export_v945_refit_v2 layer0 b2..b5 experts.
    Stores only first 256 rows of expert 0's w_bf16 (~4.5 MiB total); planes/tables load from --fit-dir."""
    for bits in (2, 3, 4, 5):
        tbl = load_file(fit_dir / f"trellis-table-{bits}bit.safetensors")["table"].float().contiguous()
        matches = sorted(fit_dir.glob(f"layer0.gate-up.fit-*.b{bits}.safetensors"))
        if not matches:
            continue
        ef = load_file(matches[0])
        st = ef["start_state"][:1].contiguous()
        sc = ef["scale"][:1].float().contiguous()
        pls = [ef[f"plane.{p}"][:1].contiguous() for p in range(bits)]
        cols = int(pls[0].shape[-1]) * 8
        shifts = torch.tensor(cut_trellis._UNPACK_SHIFTS, dtype=torch.uint8)
        p0 = cut_trellis.unpack_bits_device(pls[0], cols, shifts)
        win = cut_trellis.windows_from_path(st, p0, cut_trellis.STATE_BITS)
        ch = torch.zeros_like(win)
        for p in range(1, bits):
            ch |= cut_trellis.unpack_bits_device(pls[p], cols, shifts).to(torch.int64) << (p - 1)
        u_q = tbl[win, ch]
        w_bf16 = (u_q * sc[:, None, None]).bfloat16().contiguous()
        out[f"trellis.b{bits}.w_bf16_r256"] = w_bf16[0, :256, :].contiguous()


def build_teacher_moe_oracle(out: dict[str, torch.Tensor], model_dir: Path, g: torch.Generator) -> None:
    """Exact native Teacher NVFP4 (L0) & MXFP8 (L20) oracle on real Inkling-2-Mini experts (E=0..63).
    Stores only moe.x + y_ref (~1.8 MiB total); real weights are loaded from --model-dir on GPU."""
    ckpt = model_dir / "model-00001-of-00001.safetensors"
    T = 128
    H = 2304
    I = 1152
    E_LOC = 64
    bt = expert_formats.nvfp4_byte_table("cpu")

    x = (torch.randn((T, H), generator=g, dtype=torch.float32) * 0.4).bfloat16()
    out["moe.x"] = x.contiguous()

    with safe_open(ckpt, framework="pt", device="cpu") as f:
        for tag, li, is_nv4 in (("nv4", 0, True), ("mx8", 20, False)):
            pfx = f"model.llm.layers.{li}.mlp."
            gw = f.get_tensor(pfx + "gate.weight").float()
            gb = f.get_tensor(pfx + "gate.bias").float()

            scores = torch.sigmoid(x.float() @ gw.T)
            chosen = torch.topk(scores + gb, 8, dim=-1).indices
            rw = scores.gather(1, chosen)
            rw = (rw / (rw.sum(dim=-1, keepdim=True) + 1e-20)) * 8.0

            w13_c = f.get_tensor(pfx + "experts.w13_weight")[:E_LOC]
            w13_s = f.get_tensor(pfx + "experts.w13_weight_scale")[:E_LOC]
            w2_c = f.get_tensor(pfx + "experts.w2_weight")[:E_LOC]
            w2_s = f.get_tensor(pfx + "experts.w2_weight_scale")[:E_LOC]

            def split_rows(t: torch.Tensor) -> torch.Tensor:
                return t.view(E_LOC, I, 2, *t.shape[2:]).transpose(1, 2).reshape(E_LOC, 2 * I, *t.shape[2:]).contiguous()

            w13_c_split = split_rows(w13_c)
            w13_s_split = split_rows(w13_s)

            if is_nv4:
                w13_fac = (
                    f.get_tensor(pfx + "experts.w13_weight_amax")[:E_LOC].float()
                    / f.get_tensor(pfx + "experts.w13_weight_outer_scale_denominator")[:E_LOC].float()
                )
                w2_fac = (
                    f.get_tensor(pfx + "experts.w2_weight_amax")[:E_LOC].float()
                    / f.get_tensor(pfx + "experts.w2_weight_outer_scale_denominator")[:E_LOC].float()
                )

            total = torch.zeros((T, H), dtype=torch.float32)
            for eid in range(E_LOC):
                rows, slot = torch.where(chosen == eid)
                if rows.numel() == 0:
                    continue
                if is_nv4:
                    w_gu = expert_formats.unpack_nvfp4(w13_c_split[eid], w13_s_split[eid], w13_fac[eid : eid + 1], bt)
                    w_dn = expert_formats.unpack_nvfp4(w2_c[eid], w2_s[eid], w2_fac[eid : eid + 1], bt)
                    inp = expert_formats.round_rows_to_nvfp4_fouroversix(x[rows].float())
                else:
                    w_gu = expert_formats.unpack_mxfp8(w13_c_split[eid], w13_s_split[eid])
                    w_dn = expert_formats.unpack_mxfp8(w2_c[eid], w2_s[eid])
                    inp = expert_formats.round_rows_to_mxfp8(x[rows].float())

                gu = (inp @ w_gu.T).bfloat16().float()
                g_h, u_h = gu[:, :I], gu[:, I:]
                act = _softcap(g_h, 4.0) * torch.sigmoid(g_h) * _softcap(u_h, 25.0)
                act_w = (act * rw[rows, slot][:, None]).bfloat16().float()
                if is_nv4:
                    act_q = expert_formats.round_rows_to_nvfp4_fouroversix(act_w)
                else:
                    act_q = expert_formats.round_rows_to_mxfp8(act_w)
                y = (act_q @ w_dn.T).bfloat16().float()
                total.index_add_(0, rows, y)

            out[f"moe.{tag}.y_ref"] = total.bfloat16().contiguous()
            out[f"moe.{tag}.chosen"] = chosen.to(torch.int32).contiguous()
            out[f"moe.{tag}.rw"] = rw.float().contiguous()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--fit-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    g = torch.Generator(device="cpu").manual_seed(20261209)
    tensors: dict[str, torch.Tensor] = {}
    print("Building block oracles (DepthMix, MessageGate, ShortConv, DynamicConv, TurboQuant, L2Clip)...")
    build_block_oracles(tensors, g)
    print("Building Relative-Bias + Sink FMHA oracles (sliding, global, CP=2 q_base=379)...")
    build_attn_oracle(tensors, g)
    print("Building Box-12 Trellis real b2..b5 oracles...")
    build_trellis_oracle(tensors, args.fit_dir)
    print("Building Native Teacher NVFP4 (L0) & MXFP8 (L20) MoE oracles...")
    build_teacher_moe_oracle(tensors, args.model_dir, g)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".partial")
    save_file(tensors, str(tmp))
    tmp.replace(args.out)
    sz_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"Wrote {args.out} ({len(tensors)} tensors, {sz_mb:.2f} MiB)")


if __name__ == "__main__":
    main()
