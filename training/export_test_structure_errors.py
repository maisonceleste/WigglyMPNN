#!/usr/bin/env python3
"""Export held-out test assemblies with per-residue absolute error in PDB B-factors."""

import argparse
import csv
import random
from datetime import date
from pathlib import Path
import zipfile

import numpy as np
import torch

from bfactor_model_utils import BFactorMPNN, featurize


AA3 = dict(zip("ARNDCQEGHILKMFPSTWYV", (
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
)))
ATOM_NAMES = {
    "A": ("N", "CA", "C", "O", "CB"),
    "R": ("N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"),
    "N": ("N", "CA", "C", "O", "CB", "CG", "OD1", "ND2"),
    "D": ("N", "CA", "C", "O", "CB", "CG", "OD1", "OD2"),
    "C": ("N", "CA", "C", "O", "CB", "SG"),
    "Q": ("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "NE2"),
    "E": ("N", "CA", "C", "O", "CB", "CG", "CD", "OE1", "OE2"),
    "G": ("N", "CA", "C", "O"),
    "H": ("N", "CA", "C", "O", "CB", "CG", "ND1", "CD2", "CE1", "NE2"),
    "I": ("N", "CA", "C", "O", "CB", "CG1", "CG2", "CD1"),
    "L": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2"),
    "K": ("N", "CA", "C", "O", "CB", "CG", "CD", "CE", "NZ"),
    "M": ("N", "CA", "C", "O", "CB", "CG", "SD", "CE"),
    "F": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    "P": ("N", "CA", "C", "O", "CB", "CG", "CD"),
    "S": ("N", "CA", "C", "O", "CB", "OG"),
    "T": ("N", "CA", "C", "O", "CB", "OG1", "CG2"),
    "W": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE2", "CE3", "NE1", "CZ2", "CZ3", "CH2"),
    "Y": ("N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"),
    "V": ("N", "CA", "C", "O", "CB", "CG1", "CG2"),
}
CHAIN_IDS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


def discover_test_chains(data_dir: Path, seed: int, resolution_cutoff: float) -> list[dict]:
    test_clusters = {int(line) for line in (data_dir / "test_clusters.txt").read_text().splitlines() if line.strip()}
    candidates = {}
    with (data_dir / "list.csv").open(newline="") as handle:
        reader = csv.reader(handle)
        next(reader)
        for row in reader:
            if len(row) < 6 or int(row[4]) not in test_clusters:
                continue
            if float(row[2]) > resolution_cutoff or date.fromisoformat(row[1]) > date(2030, 1, 1):
                continue
            pdb_id, chain_id = row[0].split("_", 1)
            pdb_dir = data_dir / "pdb" / pdb_id[1:3] / pdb_id
            chain_path = Path(f"{pdb_dir}_{chain_id}.pt")
            metadata_path = Path(f"{pdb_dir}.pt")
            if chain_path.is_file() and metadata_path.is_file() and pdb_id not in candidates:
                candidates[pdb_id] = {
                    "pdb_id": pdb_id,
                    "chain_id": chain_id,
                    "cluster_id": int(row[4]),
                    "chain_path": chain_path,
                    "metadata_path": metadata_path,
                }
    result = list(candidates.values())
    random.Random(seed).shuffle(result)
    return result


def training_trim(seq: str, xyz: torch.Tensor, target: torch.Tensor, atom_mask: torch.Tensor):
    """Mirror the histidine-tag trimming performed by get_pdbs."""
    keep = np.arange(len(seq)).reshape(-1, 1)
    if seq[-6:] == "HHHHHH":
        keep = keep[:, :-6]
    if seq[:6] == "HHHHHH":
        keep = keep[:, 6:]
    if seq[-7:-1] == "HHHHHH":
        keep = keep[:, :-7]
    if seq[-8:-2] == "HHHHHH":
        keep = keep[:, :-8]
    if seq[-9:-3] == "HHHHHH":
        keep = keep[:, :-9]
    if seq[-10:-4] == "HHHHHH":
        keep = keep[:, :-10]
    if seq[1:7] == "HHHHHH":
        keep = keep[:, 7:]
    if seq[2:8] == "HHHHHH":
        keep = keep[:, 8:]
    if seq[3:9] == "HHHHHH":
        keep = keep[:, 9:]
    if seq[4:10] == "HHHHHH":
        keep = keep[:, 10:]
    idx = keep.flatten()
    return "".join(seq[i] for i in idx), xyz[idx], target[idx], atom_mask[idx]


def load_assembly(example: dict, seed: int):
    meta = torch.load(example["metadata_path"], map_location="cpu", weights_only=False)
    target_chain = example["chain_id"]
    asmb_ids = list(meta["asmb_ids"])
    asmb_chains = list(meta["asmb_chains"])
    candidates = sorted({str(a) for a, chain_list in zip(asmb_ids, asmb_chains) if target_chain in str(chain_list).split(",")})

    if not candidates:
        chain = torch.load(example["chain_path"], map_location="cpu", weights_only=False)
        return "asymmetric-unit", [{"source_chain": target_chain, "xyz": torch.as_tensor(chain["xyz"], dtype=torch.float32), "record": chain}]

    selected_id = random.Random(seed + sum(map(ord, example["pdb_id"]))).choice(candidates)
    assembly_indices = [k for k, assembly_id in enumerate(asmb_ids) if str(assembly_id) == selected_id]
    source_records = {}
    instances = []
    for k in assembly_indices:
        chain_names = sorted(set(meta["chains"]) & set(str(asmb_chains[k]).split(",")))
        xform = torch.as_tensor(meta[f"asmb_xform{k}"], dtype=torch.float32)
        if xform.ndim == 2:
            xform = xform.unsqueeze(0)
        rotation, translation = xform[:, :3, :3], xform[:, :3, 3]
        for chain_name in chain_names:
            if chain_name not in source_records:
                prefix = example["metadata_path"].with_suffix("")
                source_records[chain_name] = torch.load(
                    Path(f"{prefix}_{chain_name}.pt"), map_location="cpu", weights_only=False
                )
            record = source_records[chain_name]
            xyz = torch.as_tensor(record["xyz"], dtype=torch.float32)
            xyz_transformed = torch.einsum("bij,raj->brai", rotation, xyz) + translation[:, None, None, :]
            for copy_index, coords in enumerate(xyz_transformed):
                instances.append({"source_chain": chain_name, "xyz": coords, "record": record, "assembly_index": k, "copy_index": copy_index})

    if not instances or not any(item["source_chain"] == target_chain for item in instances):
        raise ValueError(f"Selected assembly {selected_id} does not contain target chain {target_chain}")
    return selected_id, instances


def make_entry(instances):
    if len(instances) > len(CHAIN_IDS):
        raise ValueError(f"Assembly contains {len(instances)} chain copies; PDB chain IDs support at most {len(CHAIN_IDS)}")
    entry = {"masked_list": [], "visible_list": [], "num_of_chains": len(instances)}
    mapped = []
    for index, instance in enumerate(instances):
        letter = CHAIN_IDS[index]
        record = instance["record"]
        seq = str(record["seq"])
        xyz = torch.as_tensor(instance["xyz"], dtype=torch.float32)
        target = torch.as_tensor(record["bfac_residue_norm"], dtype=torch.float32)
        atom_mask = torch.as_tensor(record["mask"], dtype=torch.bool)
        if len(seq) != len(xyz) or len(seq) != len(target) or len(seq) != len(atom_mask):
            raise ValueError(f"Residue fields have inconsistent lengths for {instance['source_chain']}")
        seq, xyz, target, atom_mask = training_trim(seq, xyz, target, atom_mask)
        if len(seq) < 4:
            raise ValueError(f"Too few residues after training-compatible tag trimming: {instance['source_chain']}")
        entry[f"seq_chain_{letter}"] = seq
        entry[f"bfac_chain_{letter}"] = target.numpy()
        entry[f"coords_chain_{letter}"] = {
            f"{atom}_chain_{letter}": xyz[:, atom_index, :].numpy()
            for atom, atom_index in (("N", 0), ("CA", 1), ("C", 2), ("O", 3))
        }
        entry["visible_list"].append(letter)
        mapped.append({**instance, "letter": letter, "seq": seq, "xyz": xyz, "target": target, "atom_mask": atom_mask})
    entry["seq"] = "".join(item["seq"] for item in mapped)
    entry["bfac_residue_norm"] = np.concatenate([item["target"].numpy() for item in mapped])
    if len(entry["seq"]) > 10000:
        raise ValueError(f"Assembly sequence length {len(entry['seq'])} exceeds the training limit")
    return entry, mapped


def write_pdb(path: Path, mapped, predictions, errors):
    lines = [
        "REMARK   B-FACTOR COLUMN STORES ABSOLUTE ERROR IN NORMALIZED RESIDUE B-FACTOR",
        "REMARK   RESIDUE NUMBERS FOLLOW SEQUENCE POSITION; UNRESOLVED BACKBONE RESIDUES ARE OMITTED",
    ]
    serial = 1
    offset = 0
    residue_rows = []
    structure_errors = []
    for item in mapped:
        chain_id = item["letter"]
        seq, xyz, target, atom_mask = item["seq"], item["xyz"].numpy(), item["target"].numpy(), item["atom_mask"].numpy()
        length = len(seq)
        pred = predictions[offset:offset + length]
        abs_error = errors[offset:offset + length]
        offset += length
        model_valid = np.isfinite(pred) & np.isfinite(target) & np.isfinite(abs_error)
        structure_errors.extend(abs_error[model_valid].tolist())
        for residue_index, aa in enumerate(seq):
            if aa not in AA3 or not model_valid[residue_index]:
                continue
            for atom_index, atom_name in enumerate(ATOM_NAMES[aa]):
                coord = xyz[residue_index, atom_index]
                if atom_index >= atom_mask.shape[1] or not atom_mask[residue_index, atom_index] or not np.isfinite(coord).all():
                    continue
                atom_field = f" {atom_name:<3s}"
                element = atom_name[0]
                lines.append(
                    f"ATOM  {serial:5d} {atom_field} {AA3[aa]:>3s} {chain_id}{residue_index + 1:4d}    "
                    f"{coord[0]:8.3f}{coord[1]:8.3f}{coord[2]:8.3f}{1.0:6.2f}{abs_error[residue_index]:6.2f}          {element:>2s}"
                )
                serial += 1
            residue_rows.append({
                "output_chain": chain_id,
                "source_chain": item["source_chain"],
                "residue_number": residue_index + 1,
                "amino_acid": aa,
                "target_normalized_bfactor": float(target[residue_index]),
                "prediction": float(pred[residue_index]),
                "signed_error_prediction_minus_target": float(pred[residue_index] - target[residue_index]),
                "absolute_error_bfactor": float(abs_error[residue_index]),
            })
        lines.append(f"TER   {serial:5d}      {AA3.get(seq[-1], 'UNK'):>3s} {chain_id}{len(seq):4d}")
        serial += 1
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")
    return residue_rows, structure_errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--resolution-cutoff", type=float, default=3.5)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    capability = torch.cuda.get_device_capability(0)
    if capability < (7, 5):
        raise RuntimeError(f"GPU compute capability {capability} is unsupported by this PyTorch build")

    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = BFactorMPNN(node_features=128, edge_features=128, hidden_dim=128,
                        num_encoder_layers=3, k_neighbors=48, dropout=0.1, augment_eps=0.2)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval().to("cuda")

    candidates = discover_test_chains(args.data, args.seed, args.resolution_cutoff)
    summaries = []
    all_residues = []
    all_abs_errors = []
    chosen_pdbs = set()
    for candidate_number, example in enumerate(candidates):
        if example["pdb_id"] in chosen_pdbs:
            continue
        try:
            assembly_id, instances = load_assembly(example, args.seed + candidate_number)
            entry, mapped = make_entry(instances)
            # Preserve assembly chain order so predictions map directly back to PDB chain copies.
            original_shuffle = random.shuffle
            random.shuffle = lambda sequence: None
            try:
                X, S, mask, lengths, chain_M, residue_idx, mask_self, chain_encoding, bfac_target = featurize([entry], "cuda")
            finally:
                random.shuffle = original_shuffle
            with torch.no_grad():
                prediction = model(X, mask, residue_idx, chain_encoding)[0, :len(entry["seq"])].float().cpu().numpy()
            target = np.asarray(entry["bfac_residue_norm"], dtype=np.float32)
            input_mask = mask[0, :len(entry["seq"])].detach().cpu().numpy() > 0
            prediction[~input_mask] = np.nan
            valid = np.isfinite(prediction) & np.isfinite(target)
            if not valid.any():
                raise ValueError("No finite model inputs in selected structure")
            signed = prediction - target
            absolute = np.abs(signed)
            filename = f"{example['pdb_id']}_{example['chain_id']}_abs_error.pdb"
            residue_rows, structure_errors = write_pdb(args.output / filename, mapped, prediction, absolute)
            if not structure_errors:
                raise ValueError("No valid residue coordinates were written")
            errors = np.asarray(structure_errors, dtype=np.float64)
            summaries.append({
                "pdb_id": example["pdb_id"],
                "test_chain_id": f"{example['pdb_id']}_{example['chain_id']}",
                "test_cluster_id": example["cluster_id"],
                "assembly_id": assembly_id,
                "chain_copies": len(mapped),
                "residues_written": len(residue_rows),
                "mae": float(np.mean(errors)),
                "rmse": float(np.sqrt(np.mean(errors ** 2))),
                "max_absolute_error": float(np.max(errors)),
                "pdb_file": filename,
            })
            for row in residue_rows:
                all_residues.append({**row, "pdb_id": example["pdb_id"], "test_chain_id": f"{example['pdb_id']}_{example['chain_id']}"})
            all_abs_errors.extend(errors.tolist())
            chosen_pdbs.add(example["pdb_id"])
            print(f"Exported {filename}: {len(residue_rows)} residues, MAE={np.mean(errors):.4f}")
            if len(summaries) == args.count:
                break
        except Exception as error:
            print(f"Skipped {example['pdb_id']}_{example['chain_id']}: {error}")

    if len(summaries) != args.count:
        raise RuntimeError(f"Only exported {len(summaries)} of {args.count} requested structures")

    with (args.output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    residue_fields = list(all_residues[0])
    with (args.output / "per_residue_errors.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=residue_fields)
        writer.writeheader()
        writer.writerows(all_residues)

    color_max = max(float(np.percentile(all_abs_errors, 95)), 0.01)
    pml = ["# Load all 10 structures; PDB B-factor stores absolute prediction error.", "bg_color white", "set cartoon_fancy_helices, 1"]
    for item in summaries:
        obj = Path(item["pdb_file"]).stem
        pml.append(f"load {item['pdb_file']}, {obj}")
        pml.append(f"show cartoon, {obj}")
        pml.append(f"spectrum b, blue_white_red, {obj}, 0, {color_max:.3f}")
    (args.output / "view_errors.pml").write_text("\n".join(pml) + "\n")
    readme = f"""# PyMOL error structures

These {len(summaries)} structures come from distinct entries in the held-out test split. The model used is the finite best-validation checkpoint from epoch {checkpoint.get('epoch')}.

Each PDB B-factor field stores the **absolute per-residue error** `|prediction - target|` in normalized B-factor units. All atoms in one residue share that value. Assembly copies use the coordinates and transforms from the processed dataset; chain IDs are assigned for the exported assembly, and residue numbers follow sequence positions, leaving gaps where residues have no usable backbone coordinates. `per_residue_errors.csv` also contains target, prediction, signed error, and absolute error for model-valid residues.

Open PyMOL in this directory and run `@view_errors.pml`. The shared color range is 0 to {color_max:.3f}; values above that range are clipped in the display, while the PDB B-factor fields retain the actual errors.

`summary.csv` lists each selected test chain, assembly, and its aggregate error. Selection was deterministic (seed {args.seed}) and restricted to the held-out test clusters.
"""
    (args.output / "README.md").write_text(readme)
    archive = args.output.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for output_file in sorted(args.output.iterdir()):
            bundle.write(output_file, arcname=f"{args.output.name}/{output_file.name}")
    print(f"Wrote {len(summaries)} PDBs to {args.output}")
    print(f"Shared PyMOL scale: 0 to {color_max:.3f}; archive: {archive}")


if __name__ == "__main__":
    main()
