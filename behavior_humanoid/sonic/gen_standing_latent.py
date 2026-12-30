#!/usr/bin/env python3
"""Generate the calibrated 'standing' SONIC latent for a checkpoint variant.

The standing latent seeds SonicPolicy's decoder tokens on reset (see
sonic_policy._load_standing_latent). It is checkpoint-specific: each variant's
encoder maps the calibrated standing pose to different tokens. This script
reproduces the seed the runtime would compute — feed the calibrated default
XRT pose through the variant's SMPL encoder with an identity robot heading —
and writes it to sonic_utils/human_data/.

Usage (inside the bh conda env, from the repo root):
    python -m behavior_humanoid.sonic.gen_standing_latent --variant low_latency
    python -m behavior_humanoid.sonic.gen_standing_latent --variant v1_1
    python -m behavior_humanoid.sonic.gen_standing_latent --variant release --check-only

--check-only compares the computed latent against the bundled npz instead of
overwriting it (sanity check that this script reproduces the shipped asset).
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from behavior_humanoid.config import (
    default_xrt_pose_path, sonic_encoder_path,
)
from .sonic_policy import (
    SonicPolicy, _HUMAN_DATA_DIR, _STANDING_LATENT_FILES,
)


class _OnnxWrapper:
    """Minimal CPU ONNX wrapper matching sonic_wbc._OnnxDecoder's interface."""

    def __init__(self, path: str):
        import onnxruntime as ort
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, obs_tensor):
        import torch
        obs_np = (obs_tensor.detach().cpu().numpy()
                  if isinstance(obs_tensor, torch.Tensor)
                  else np.asarray(obs_tensor, dtype=np.float32))
        out = self.session.run(None, {self.input_name: obs_np})
        return torch.from_numpy(out[0].astype(np.float32))


def compute_standing_latent(variant: str) -> np.ndarray:
    encoder = _OnnxWrapper(sonic_encoder_path(variant))
    policy = SonicPolicy(None, None, device="cpu", encoder_wrapper=encoder,
                         encoder_mode="smpl", variant=variant)
    default_pose = np.asarray(
        np.load(default_xrt_pose_path(variant))["xrt_raw_body_poses"],
        dtype=np.float32,
    ).reshape(24, 7)
    identity = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    policy.update_smpl_data(default_pose, identity)
    enc_obs = policy._build_encoder_obs_smpl(identity)
    return policy._run_encoder(enc_obs).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", default="low_latency",
                    choices=sorted(SonicPolicy.VARIANTS))
    ap.add_argument("--check-only", action="store_true",
                    help="compare against the bundled npz instead of writing")
    args = ap.parse_args()

    latent = compute_standing_latent(args.variant)
    out_path = os.path.join(_HUMAN_DATA_DIR, _STANDING_LATENT_FILES[args.variant])

    if args.check_only:
        bundled = np.load(out_path)["latent"].astype(np.float32)
        err = float(np.abs(latent - bundled).max())
        cos = float(np.dot(latent, bundled)
                    / (np.linalg.norm(latent) * np.linalg.norm(bundled) + 1e-12))
        print(f"[gen_standing_latent] {args.variant}: max|Δ|={err:.6f} "
              f"cos={cos:.6f} vs {out_path}")
        return

    np.savez(out_path, latent=latent)
    print(f"[gen_standing_latent] wrote {out_path} "
          f"(|latent|={np.linalg.norm(latent):.4f})")


if __name__ == "__main__":
    main()
