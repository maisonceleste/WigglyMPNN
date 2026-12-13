#!/usr/bin/env python3
"""Add normalized per-residue B-factor targets to ProteinMPNN .pt datasets.

For each PDB structure, atom B-factors are averaged within each residue using
the atom mask. Those residue means are then divided by the mean residue B-factor
for the whole structure. Original files are left untouched; processed files are
written to a parallel output directory with ``bfac_residue`` and
``bfac_residue_norm`` fields.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import torch


def process_dataset(input_dir: Path, output_dir: Path) -> tuple[int, int]:
    source_root = input_dir / "pdb"
    if not source_root.is_dir():
        raise FileNotFoundError(f"Expected dataset PDB directory at {source_root}")

    chain_files_by_pdb: dict[str, list[Path]] = defaultdict(list)
    for path in source_root.glob("*/*.pt"):
        # Metadata is named PDBID.pt; chain records are PDBID_CHAINID.pt.
        if "_" in path.stem:
            pdb_id = path.stem.split("_", 1)[0]
            chain_files_by_pdb[pdb_id].append(path)

    processed = 0
    skipped = 0
    for pdb_id, paths in sorted(chain_files_by_pdb.items()):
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

    # Copy per-PDB assembly metadata unchanged so the output remains usable by
    # the repository's existing dataset loader.
    for metadata_path in source_root.glob("*/*.pt"):
        if "_" not in metadata_path.stem:
            destination = output_dir / metadata_path.relative_to(input_dir)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                destination.write_bytes(metadata_path.read_bytes())

    # Keep the dataset index and split files alongside the mirrored pdb tree.
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("list.csv", "valid_clusters.txt", "test_clusters.txt", "README"):
        source = input_dir / name
        if source.is_file():
            destination = output_dir / name
            if not destination.exists():
                destination.write_bytes(source.read_bytes())
    return processed, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Extracted dataset directory")
    parser.add_argument("--output", type=Path, required=True, help="Output directory (originals are preserved)")
    args = parser.parse_args()
    processed, skipped = process_dataset(args.input, args.output)
    print(f"Processed {processed} chain files; skipped {skipped} files without usable B-factor data.")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
