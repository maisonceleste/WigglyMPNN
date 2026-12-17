#!/usr/bin/env python3
"""Add normalized per-residue B-factor targets to ProteinMPNN .pt datasets.

For each PDB structure, atom B-factors are averaged within each residue using
the atom mask. Those residue means are then divided by the mean residue B-factor
for the whole structure. Original files are left untouched; processed files are
written to a parallel output directory with ``bfac_residue`` and
``bfac_residue_norm`` fields.
"""

import argparse
import csv
import random
from pathlib import Path

import torch


def prepare_sample(input_dir: Path, output_dir: Path, fraction: float, seed: int) -> list[str]:
    """Choose whole PDB entries and write a filtered dataset index."""
    source_list = input_dir / "list.csv"
    if not source_list.is_file():
        raise FileNotFoundError(f"Expected dataset index at {source_list}")
    with source_list.open(newline="") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        raise ValueError(f"Dataset index is empty: {source_list}")
    pdb_ids = sorted({row[0].split("_", 1)[0] for row in rows[1:] if row})
    if not pdb_ids:
        raise ValueError(f"No PDB IDs found in {source_list}")
    count = max(1, round(len(pdb_ids) * fraction))
    selected = sorted(random.Random(seed).sample(pdb_ids, count))
    selected_set = set(selected)

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "sampled_pdb_ids.txt").open("w") as handle:
        handle.write("\n".join(selected) + "\n")
    with (output_dir / "list.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(rows[0])
        writer.writerows(row for row in rows[1:] if row and row[0].split("_", 1)[0] in selected_set)
    for name in ("valid_clusters.txt", "test_clusters.txt", "README"):
        source = input_dir / name
        if source.is_file():
            (output_dir / name).write_bytes(source.read_bytes())
    print(f"Selected {count}/{len(pdb_ids)} PDB entries ({count / len(pdb_ids):.1%}); seed={seed}")
    return selected


def process_dataset(input_dir: Path, output_dir: Path, pdb_ids: list[str], shard_rank: int, num_shards: int) -> tuple[int, int]:
    source_root = input_dir / "pdb"
    if not source_root.is_dir():
        raise FileNotFoundError(f"Expected dataset PDB directory at {source_root}")

    processed = 0
    skipped = 0
    for pdb_id in pdb_ids[shard_rank::num_shards]:
        pdb_dir = source_root / pdb_id[1:3]
        paths = sorted(pdb_dir.glob(f"{pdb_id}_*.pt"))
        if not paths:
            print(f"WARNING: no chain files found for {pdb_id}")
            continue
        # Preserve assembly metadata for this PDB; each entry belongs to one shard.
        metadata_path = pdb_dir / f"{pdb_id}.pt"
        if metadata_path.is_file():
            destination = output_dir / metadata_path.relative_to(input_dir)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(metadata_path.read_bytes())
        records = []
        all_residue_means = []
        for path in paths:
            record = torch.load(path, map_location="cpu", weights_only=False)
            if "bfac" not in record or "mask" not in record:
                skipped += 1
                continue

            bfac = torch.as_tensor(record["bfac"], dtype=torch.float32)
            mask = torch.as_tensor(record["mask"], dtype=torch.bool)
            if bfac.shape != mask.shape or bfac.ndim != 2:
                raise ValueError(f"Unexpected bfac/mask shapes in {path}: {bfac.shape}, {mask.shape}")

            valid = mask & torch.isfinite(bfac)
            counts = valid.sum(dim=1)
            residue_means = torch.zeros(bfac.shape[0], dtype=torch.float32)
            has_atoms = counts > 0
            safe_bfac = torch.where(valid, bfac, torch.zeros_like(bfac))
            residue_means[has_atoms] = safe_bfac.sum(dim=1)[has_atoms] / counts[has_atoms]
            records.append((path, record, residue_means, has_atoms))
            if has_atoms.any():
                all_residue_means.append(residue_means[has_atoms])

        if not all_residue_means:
            skipped += len(paths)
            continue

        structure_mean = torch.cat(all_residue_means).mean()
        if not torch.isfinite(structure_mean):
            raise ValueError(f"Cannot normalize {pdb_id}: invalid structure mean {structure_mean}")

        for path, record, residue_means, has_atoms in records:
            normalized = torch.zeros_like(residue_means)
            # An all-zero structure has no meaningful scale; retain zero targets.
            if structure_mean.abs() >= 1e-12:
                normalized[has_atoms] = residue_means[has_atoms] / structure_mean
            record["bfac_residue"] = residue_means
            record["bfac_residue_norm"] = normalized
            destination = output_dir / path.relative_to(input_dir)
            destination.parent.mkdir(parents=True, exist_ok=True)
            torch.save(record, destination)
            processed += 1

    return processed, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Extracted dataset directory")
    parser.add_argument("--output", type=Path, required=True, help="Output directory (originals are preserved)")
    parser.add_argument("--prepare-sample", action="store_true", help="Create a reproducible random PDB sample and filtered index")
    parser.add_argument("--fraction", type=float, default=0.25, help="Fraction of unique PDB entries to sample")
    parser.add_argument("--seed", type=int, default=20261213, help="Random sampling seed")
    parser.add_argument("--shard-rank", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()
    if args.prepare_sample:
        if not 0 < args.fraction <= 1:
            parser.error("--fraction must be in (0, 1]")
        prepare_sample(args.input, args.output, args.fraction, args.seed)
        return
    if args.num_shards < 1 or not 0 <= args.shard_rank < args.num_shards:
        parser.error("--shard-rank must be in [0, --num-shards)")
    manifest = args.output / "sampled_pdb_ids.txt"
    if not manifest.is_file():
        parser.error(f"Missing sample manifest {manifest}; run with --prepare-sample first")
    pdb_ids = manifest.read_text().splitlines()
    processed, skipped = process_dataset(args.input, args.output, pdb_ids, args.shard_rank, args.num_shards)
    print(f"Processed {processed} chain files; skipped {skipped} files without usable B-factor data.")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
