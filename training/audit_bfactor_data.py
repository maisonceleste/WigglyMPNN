#!/usr/bin/env python3
"""Audit processed B-factor targets, available splits, and a constant baseline."""

import argparse
from pathlib import Path

import numpy as np
import torch

from bfactor_data_utils import build_training_clusters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Processed dataset directory")
    parser.add_argument("--resolution-cutoff", type=float, default=3.5)
    args = parser.parse_args()
    root = args.dataset
    params = {
        "LIST": str(root / "list.csv"),
        "VAL": str(root / "valid_clusters.txt"),
        "TEST": str(root / "test_clusters.txt"),
        "DIR": str(root),
        "DATCUT": "2030-01-01",
        "RESCUT": args.resolution_cutoff,
        "HOMO": 0.70,
    }
    train, valid, test = build_training_clusters(params, debug=False)
    print("Split clusters / chain entries:")
    for name, split in (("train", train), ("validation", valid), ("test", test)):
        print(f"  {name}: {len(split)} clusters / {sum(map(len, split.values()))} chain entries")

    chain_paths = list((root / "pdb").glob("*/*_*.pt"))
    malformed = []
    for path in chain_paths:
        record = torch.load(path, map_location="cpu", weights_only=False)
        seq_len = len(record.get("seq", ""))
        target = torch.as_tensor(record.get("bfac_residue_norm", []))
        xyz = torch.as_tensor(record.get("xyz", []))
        if target.ndim != 1 or target.numel() != seq_len or xyz.shape[0] != seq_len:
            malformed.append(f"{path}: sequence={seq_len}, xyz={tuple(xyz.shape)}, target={tuple(target.shape)}")
        elif not torch.isfinite(target).all():
            malformed.append(f"{path}: target contains non-finite values")
    print(f"Target alignment: {len(chain_paths) - len(malformed)}/{len(chain_paths)} chain files pass shape and finite-value checks")
    for problem in malformed[:10]:
        print(f"  ERROR {problem}")

    test_chains = sorted({item[0] for group in test.values() for item in group})
    targets = []
    for chain_id in test_chains:
        pdb_id, chain = chain_id.split("_", 1)
        path = root / "pdb" / pdb_id[1:3] / f"{pdb_id}_{chain}.pt"
        if not path.is_file():
            continue
        record = torch.load(path, map_location="cpu", weights_only=False)
        target = torch.as_tensor(record["bfac_residue_norm"], dtype=torch.float64)
        targets.append(target[torch.isfinite(target)])
    if targets:
        values = torch.cat(targets)
        error = values - 1.0
        baseline_mse = error.square().mean().item()
        baseline_mae = error.abs().mean().item()
        print(f"Test constant-1.0 baseline ({values.numel()} residues): MSE={baseline_mse:.6f}, MAE={baseline_mae:.6f}, RMSE={np.sqrt(baseline_mse):.6f}")
    else:
        print("Test constant-1.0 baseline unavailable: no test targets found")

    if malformed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
