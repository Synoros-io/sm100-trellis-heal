#!/usr/bin/env python3
# SPDX-License-Identifier: FSL-1.1-ALv2
"""Offline one-time converter: teacher_sculptor_basis_L6_L23.pt -> pure safetensors.

Verifies the pinned SHA-256 of the source PyTorch basis file and writes a pure FP32
safetensors file that C++ `sculptor.hpp` mmaps directly with zero Python/PyTorch runtime deps.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch
from safetensors.torch import save_file

PINNED_T3_SHA256 = "441bf265d85ada855fcefd1f83e443535da802436ddf7e98783d4d3aead0b275"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--src",
        type=Path,
        required=True,
        help="Path to teacher_sculptor_basis_L6_L23.pt",
    )
    p.add_argument(
        "--dst",
        type=Path,
        required=True,
        help="Output .safetensors path",
    )
    p.add_argument(
        "--expected-sha256",
        type=str,
        default=PINNED_T3_SHA256,
        help="Expected SHA-256 hex digest of source .pt file",
    )
    args = p.parse_args()

    got = sha256_file(args.src)
    if args.expected_sha256 and got != args.expected_sha256:
        raise SystemExit(f"SHA-256 mismatch for {args.src}: expected {args.expected_sha256}, got {got}")

    obj = torch.load(args.src, map_location="cpu", weights_only=False)
    attn_dirs = obj["attn_dirs"]

    tensors: dict[str, torch.Tensor] = {}
    for li in range(6, 24):
        entry = attn_dirs[li] if li in attn_dirs else attn_dirs[str(li)]
        for name in ("u_orth", "u_bias", "h_hat"):
            t = entry[name].detach().to(dtype=torch.float32).contiguous()
            if t.shape != (2304,):
                raise SystemExit(f"Unexpected shape for L{li}.{name}: {tuple(t.shape)}")
            tensors[f"L{li}.{name}"] = t

    args.dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.dst.with_suffix(".partial")
    save_file(
        tensors,
        str(tmp),
        metadata={
            "source_pt_sha256": got,
            "policy": "Loop50_Coda100_wo_ud",
            "layers": "6..23",
        },
    )
    tmp.replace(args.dst)
    print(f"Wrote {args.dst} ({len(tensors)} FP32 tensors, source_pt_sha256={got})")


if __name__ == "__main__":
    main()
