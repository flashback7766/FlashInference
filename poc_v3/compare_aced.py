#!/usr/bin/env python3
"""Compare ACED GGUF (Rust CPU reference) against PyTorch CPU logits.

Usage:
  cargo build --release -p flashmoe
  python3 poc_v3/export_gguf.py --config modal --kda \
      --checkpoint checkpoints/exp4_step500.pt --out checkpoints/flashlm_poc.gguf
  python3 poc_v3/compare_aced.py \
      --checkpoint checkpoints/exp4_step500.pt --gguf checkpoints/flashlm_poc.gguf \
      --tokens 1,2,3,4 --config modal --kda
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from config import poc_modal, poc_tiny  # noqa: E402
from model import CEDModel  # noqa: E402


def load_model(checkpoint: Path, config: str, kda: bool) -> CEDModel:
    cfg = poc_modal() if config == "modal" else poc_tiny()
    cfg.use_kda = kda
    cfg.use_grouped_mm = False
    model = CEDModel(cfg).float()
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--gguf", required=True, type=Path)
    ap.add_argument("--config", choices=("modal", "tiny"), default="modal")
    ap.add_argument("--kda", action="store_true")
    ap.add_argument("--tokens", default="1,2,3,4")
    ap.add_argument("--seg-len", type=int, default=4096, help="accepted for compatibility; comparison runs without segments")
    ap.add_argument("--flashmoe", default=None, help="path to the flashmoe binary (default: target/release/flashmoe)")
    ap.add_argument("--dump", type=Path, default=None, help="compare against an existing Rust f32 dump instead of re-running")
    args = ap.parse_args()

    tokens = [int(t) for t in args.tokens.split(",") if t.strip() != ""]
    model = load_model(args.checkpoint, args.config, args.kda)

    with torch.no_grad():
        pt_logits, _ = model(torch.tensor(tokens, dtype=torch.long).unsqueeze(0), labels=None, seg_ids=None)
    pt = pt_logits[0].numpy().astype(np.float32)

    dump_path = args.dump
    if dump_path is None:
        flashmoe = args.flashmoe
        if flashmoe is None:
            candidate = Path("target/release/flashmoe")
            flashmoe = str(candidate if candidate.exists() else "flashmoe")
        tmp = tempfile.NamedTemporaryFile(prefix="aced_rs_", suffix=".bin", delete=False)
        tmp.close()
        dump_path = Path(tmp.name)
        cmd = [
            flashmoe,
            "aced-forward",
            str(args.gguf),
            "--tokens",
            ",".join(str(t) for t in tokens),
            "--dump",
            str(dump_path),
            "--top",
            "0",
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        print("ran:", " ".join(cmd))

    rs = np.fromfile(dump_path, dtype=np.float32)
    if rs.size != pt.size:
        raise SystemExit(f"size mismatch: rust has {rs.size}, pytorch has {pt.size}")
    rs = rs.reshape(pt.shape)

    diff = np.abs(pt - rs)
    denom = np.maximum(np.abs(pt), 1e-6)
    pt_last = pt[-1].argsort()[-5:][::-1].tolist()
    rs_last = rs[-1].argsort()[-5:][::-1].tolist()
    top1_match = float((pt.argsort(-1)[:, -1] == rs.argsort(-1)[:, -1]).mean())

    print(f"tokens: {tokens}")
    print(f"max_abs_diff:  {diff.max():.6e}")
    print(f"mean_abs_diff: {diff.mean():.6e}")
    print(f"max_rel_diff:  {(diff / denom).max():.6e}")
    print(f"pytorch std:   {pt.std():.6f}   rust std: {rs.std():.6f}")
    print(f"top-1 match (all positions): {top1_match:.3f}")
    print(f"last-token top-5 pt: {pt_last}")
    print(f"last-token top-5 rs: {rs_last}")
    ok = diff.max() < 1e-3 and top1_match == 1.0
    print("OK" if ok else "MISMATCH")


if __name__ == "__main__":
    main()
