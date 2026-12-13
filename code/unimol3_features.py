"""Frozen Uni-Mol3 drug features from package-local checkpoints and vocabulary.

SMILES -> deterministic RDKit 3D conformer -> the author's Uni-Tokenizer ->
3D-SMILES -> molecular-pretrained T5 encoder, first token readout. The released
molecular checkpoint is 256-dimensional; output width comes from its tensors.
No atom cropping, sequence truncation, zero/previous-drug fallback or downloads.
Only successful drug rows enter the feature array; every failure is reported.
"""
import argparse
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from unimol3_vocab import UniMol3Vocabulary

ROOT = Path(__file__).resolve().parents[1]
AUTHOR_COMMIT = "6afe86d9632b10729640a5bc82357c8e594f288b"
ATOM_TOKEN = re.compile(r"\[[^\]]+\]|Br|Cl|[BCNOPSFIbcnops]")
BRACKET_ELEMENT = re.compile(r"\[(?:\d+)?([A-Z][a-z]?|se|as|[bcnops]|\*)")


class DrugEncodingError(ValueError):
    """An explicit molecule-specific exclusion, not a model loading error."""


def local_path(value):
    value = Path(value)
    if value.is_absolute():
        raise ValueError("Use paths relative to the package root")
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("Path escapes the package root")
    return path


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def atom_spans(smiles, mol):
    """Match each RDKit atom to its SMILES element span, including brackets."""
    from rdkit import Chem
    tokens = list(ATOM_TOKEN.finditer(smiles))
    atoms = list(mol.GetAtoms())
    if len(tokens) != len(atoms):
        raise DrugEncodingError("smiles_atom_alignment_failed")
    spans = []
    periodic = Chem.GetPeriodicTable()
    for token, atom in zip(tokens, atoms):
        text = token.group()
        if text.startswith("["):
            element = BRACKET_ELEMENT.match(text)
            if element is None:
                raise DrugEncodingError("unsupported_bracket_atom")
            symbol = element.group(1)
            begin, end = token.start() + element.start(1), token.start() + element.end(1)
        else:
            symbol, begin, end = text, token.start(), token.end()
        if symbol == "*" or periodic.GetAtomicNumber(symbol.capitalize()) != atom.GetAtomicNum():
            raise DrugEncodingError("smiles_atom_identity_mismatch")
        spans.append((begin, end))
    return spans


def render_3d_smiles(smiles, spans, indices):
    if len(spans) != len(indices):
        raise DrugEncodingError("tokenizer_atom_count_mismatch")
    parts, previous = [], 0
    for (begin, end), index in zip(spans, indices):
        if not 0 <= int(index) < 1024:
            raise DrugEncodingError("tokenizer_code_out_of_vocabulary")
        parts.extend((smiles[previous:begin], f"</{int(index):04d}]"))
        previous = end
    parts.append(smiles[previous:])
    return "".join(parts)


def prepare_smiles(smiles, max_atoms=512, max_tokens=400):
    from rdkit import Chem
    if not isinstance(smiles, str) or not smiles.strip():
        raise DrugEncodingError("missing_smiles")
    if any(char.isspace() for char in smiles.strip()):
        raise DrugEncodingError("whitespace_inside_smiles")
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        raise DrugEncodingError("invalid_smiles")
    if any(a.GetAtomicNum() == 1 and a.GetIsotope() for a in mol.GetAtoms()):
        raise DrugEncodingError("isotopic_hydrogen_not_supported")
    mol = Chem.RemoveAllHs(mol)
    if not mol.GetNumAtoms():
        raise DrugEncodingError("no_heavy_atoms")
    if mol.GetNumAtoms() > max_atoms:
        raise DrugEncodingError(f"too_many_atoms:{mol.GetNumAtoms()}>{max_atoms}")
    if any(not 1 < a.GetAtomicNum() < 119 for a in mol.GetAtoms()):
        raise DrugEncodingError("unsupported_atomic_number")
    # Atom maps are source annotations, not molecular identity. Canonicalize
    # once, then reparse so encoder atom order equals SMILES traversal order.
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    mol = Chem.MolFromSmiles(canonical)
    spans = atom_spans(canonical, mol)
    template = render_3d_smiles(canonical, spans, [0] * mol.GetNumAtoms())
    # Every learned 3D code is one token, so this checks length before 3D work.
    pieces = re.findall(r"</\d{4}]|.", template)
    if len(pieces) + 1 > max_tokens:
        raise DrugEncodingError(f"t5_sequence_too_long:{len(pieces)+1}>{max_tokens}")
    return mol, canonical, spans


def conformer_coordinates(mol, seed):
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem
    hydrated = Chem.AddHs(Chem.Mol(mol))
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.numThreads = 1
    params.enforceChirality = True
    status = AllChem.EmbedMolecule(hydrated, params)
    if status != 0:
        raise DrugEncodingError("3d_conformer_generation_failed")
    optimized = AllChem.MMFFHasAllMoleculeParams(hydrated)
    mmff_status = int(AllChem.MMFFOptimizeMolecule(hydrated, maxIters=1000)) if optimized else None
    coords = np.asarray(hydrated.GetConformer().GetPositions(), dtype=np.float32)
    keep = [a.GetIdx() for a in hydrated.GetAtoms() if a.GetAtomicNum() != 1]
    coords = coords[keep]
    if coords.shape != (mol.GetNumAtoms(), 3) or not np.isfinite(coords).all():
        raise DrugEncodingError("invalid_3d_coordinates")
    coords -= coords.mean(0, keepdims=True)
    return coords, dict(method="RDKit ETKDGv3", seed=int(seed), threads=1,
                        mmff_available=bool(optimized), mmff_status=mmff_status,
                        fallback_2d=False, centered=True)


def checkpoint(path):
    import torch
    if not path.is_file():
        raise FileNotFoundError(f"Missing local Uni-Mol3 checkpoint: {path}")
    data = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(data, dict) or not isinstance(data.get("model"), dict):
        raise ValueError("Expected original Uni-Core checkpoint with model state")
    arguments = data.get("args")
    arguments = dict(arguments) if isinstance(arguments, dict) else vars(arguments)
    state = data["model"]
    return arguments, state


class UniMol3FeatureExtractor:
    def __init__(self, weights="weights/unimol3", device="cuda", seed=42,
                 max_atoms=512, max_tokens=400, expected_dimension=None):
        import torch
        from transformers import T5Config, T5ForConditionalGeneration
        vendor = ROOT / "vendor"
        if str(vendor) not in sys.path:
            sys.path.insert(0, str(vendor))
        from unimol3_runtime.models.unimol3_tokenizer import UniMol3Model
        from unimol3_runtime.data import unimol2_dataset, molecule_dataset
        torch.set_num_threads(1)
        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        if max_atoms < 1 or max_tokens < 1 or not 0 <= seed < 2**31:
            raise ValueError("Invalid atom/token limit or conformer seed")
        self.seed, self.max_atoms, self.max_tokens = seed, max_atoms, max_tokens
        folder = local_path(weights)
        required = [folder / "tokenizer/checkpoint.pt", folder / "molecule/checkpoint.pt", folder / "vocab.pt"]
        for file in required:
            if not file.is_file() or not file.resolve().is_relative_to(ROOT):
                raise FileNotFoundError(f"Missing package-local model file: {file}")
        self.vocab = UniMol3Vocabulary(required[2])
        tok_args, tok_state = checkpoint(required[0])
        # Preserve all architecture arguments from the actual released file.
        tok_args.update(mode="infer", droppath_prob=0.0)
        self.tokenizer = UniMol3Model(SimpleNamespace(**tok_args))
        self.tokenizer.register_tokenization_head()
        self.tokenizer.load_state_dict(tok_state, strict=True)
        self.tokenizer.float().to(self.device).eval().requires_grad_(False)
        del tok_state
        mol_args, mol_state = checkpoint(required[1])
        if any(not key.startswith("T5Model.") for key in mol_state):
            raise ValueError("Expected a molecular-pretraining T5 checkpoint without extra heads")
        state = OrderedDict((key.removeprefix("T5Model."), value) for key, value in mol_state.items())
        vocabulary_size, dimension = state["shared.weight"].shape
        if vocabulary_size != len(self.vocab):
            raise ValueError(f"Vocabulary/checkpoint mismatch: {len(self.vocab)} != {vocabulary_size}")
        self.dimension = int(dimension)
        if expected_dimension is not None and self.dimension != expected_dimension:
            raise ValueError(f"Actual Uni-Mol3 output is {self.dimension}, expected {expected_dimension}")
        n_encoder = len({k.split('.')[2] for k in state if k.startswith("encoder.block.")})
        n_decoder = len({k.split('.')[2] for k in state if k.startswith("decoder.block.")})
        bins, heads = state["encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"].shape
        query_width = state["encoder.block.0.layer.0.SelfAttention.q.weight"].shape[0]
        d_ff = state["encoder.block.0.layer.1.DenseReluDense.wi.weight"].shape[0]
        if self.dimension != int(mol_args["encoder_embed_dim"]) or n_encoder != int(mol_args["encoder_layers"]):
            raise ValueError("Checkpoint tensor shapes disagree with saved architecture arguments")
        config = T5Config(vocab_size=int(vocabulary_size), d_model=self.dimension,
                          d_kv=int(query_width // heads), d_ff=int(d_ff), num_layers=n_encoder,
                          num_decoder_layers=n_decoder, num_heads=int(heads),
                          relative_attention_num_buckets=int(bins), feed_forward_proj="relu",
                          decoder_start_token_id=self.vocab.bos_id, eos_token_id=self.vocab.eos_id,
                          pad_token_id=self.vocab.pad_id)
        full_model = T5ForConditionalGeneration(config)
        full_model.load_state_dict(state, strict=True)
        self.encoder = full_model.encoder.float().to(self.device).eval().requires_grad_(False)
        del state, mol_state, full_model
        self.graph_features = unimol2_dataset.get_graph_features
        self.graph_from_mol = molecule_dataset.get_graph
        self.collate = unimol2_dataset.Unimol2FinetuneFeatureDataset.collater
        self.identity = dict(author_commit=AUTHOR_COMMIT,
                             weights={str(p.relative_to(ROOT)):sha256(p) for p in required},
                             tokenizer_layers=int(tok_args['encoder_layers']),
                             tokenizer_width=int(tok_args['encoder_embed_dim']),
                             molecule_layers=n_encoder, molecule_width=self.dimension,
                             vocabulary_size=len(self.vocab), readout="T5 encoder first token",
                             prefix="Fill-Mask:", model_dtype="float32", frozen=True,
                             max_atoms=max_atoms, max_tokens=max_tokens, seed=seed,
                             no_cropping=True, no_truncation=True, local_files_only=True)

    def encode(self, smiles):
        import numpy as np
        torch = self.torch
        mol, canonical, spans = prepare_smiles(smiles, self.max_atoms, self.max_tokens)
        coordinates, geometry = conformer_coordinates(mol, self.seed)
        try:
            x, edge_index, edge_attr = self.graph_from_mol(mol)
            features = self.graph_features(edge_attr, edge_index, x, False)
        except (ValueError, IndexError, AssertionError) as error:
            raise DrugEncodingError("unsupported_molecular_graph_features:" + str(error)) from error
        features['src_token'] = torch.tensor([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=torch.long)
        features['src_pos'] = torch.from_numpy(coordinates)
        batch = {k:v.to(self.device) for k,v in self.collate(None, [features]).items()}
        with torch.inference_mode():
            _, indices = self.tokenizer(batch, tokenization=True)
            codes = indices[0, :mol.GetNumAtoms()].long().cpu().tolist()
            smiles_3d = render_3d_smiles(canonical, spans, codes)
            ids = self.vocab.encode(smiles_3d, self.max_tokens)
            tensor = torch.tensor([ids], dtype=torch.long, device=self.device)
            output = self.encoder(input_ids=tensor, attention_mask=torch.ones_like(tensor),
                                  return_dict=True).last_hidden_state[0, 0]
            values = output.float().cpu().numpy()
        if values.shape != (self.dimension,) or not np.isfinite(values).all():
            raise RuntimeError("Uni-Mol3 returned invalid feature values")
        return values, dict(canonical_smiles=canonical, smiles_3d=smiles_3d,
                            heavy_atoms=mol.GetNumAtoms(), input_tokens=len(ids), geometry=geometry)


def read_records(path):
    data = json.loads(path.read_text())
    if isinstance(data, dict) and "drugs" in data:
        data = data["drugs"]
    if not isinstance(data, list):
        raise ValueError("Input must be a JSON list (or drugs list) of drug_id/smiles records")
    ids = []
    for row in data:
        if not isinstance(row, dict) or not isinstance(row.get("drug_id"), str):
            raise ValueError("Every drug requires a string drug_id")
        ids.append(row['drug_id'])
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate drug IDs would make feature alignment ambiguous")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["audit", "encode", "inspect"])
    parser.add_argument("--input", default="data/drug_structures.json")
    parser.add_argument("--weights", default="weights/unimol3")
    parser.add_argument("--out", default="data/features/drug_unimol3.npz")
    parser.add_argument("--report", default="data/features/drug_unimol3_coverage.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-atoms", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=400)
    parser.add_argument("--expected-dimension", type=int)
    args = parser.parse_args()
    if args.command == "inspect":
        extractor = UniMol3FeatureExtractor(args.weights, args.device, args.seed,
                                            args.max_atoms, args.max_tokens, args.expected_dimension)
        print(json.dumps(extractor.identity, indent=2))
        return
    records = read_records(local_path(args.input))
    output, report_path = local_path(args.out), local_path(args.report)
    if report_path.exists() or (args.command == "encode" and output.exists()):
        raise FileExistsError("Choose unused feature/report paths; existing files are never overwritten")
    extractor = None if args.command == "audit" else UniMol3FeatureExtractor(
        args.weights, args.device, args.seed, args.max_atoms, args.max_tokens, args.expected_dimension)
    coverage, successful, features = [], [], []
    for index, record in enumerate(records):
        item = dict(drug_id=record['drug_id'], input_smiles=record.get('smiles'))
        try:
            if extractor is None:
                mol, canonical, _ = prepare_smiles(record.get('smiles'), args.max_atoms, args.max_tokens)
                item.update(status="structure_supported", canonical_smiles=canonical, heavy_atoms=mol.GetNumAtoms())
            else:
                vector, detail = extractor.encode(record.get('smiles'))
                item.update(status="encoded", feature_row=len(successful), **detail)
                successful.append(record['drug_id']);features.append(vector)
        except DrugEncodingError as error:
            item.update(status="excluded", reason=str(error))
        coverage.append(item)
        if (index+1) % 25 == 0:
            print(f"Checked {index+1}/{len(records)} drugs", file=sys.stderr, flush=True)
    report = dict(command=args.command, input=str(local_path(args.input).relative_to(ROOT)),
                  total=len(records), encoded=len(successful),
                  excluded=sum(x['status']=='excluded' for x in coverage),
                  model=extractor.identity if extractor else None, rows=coverage)
    write_json(report_path, report)
    if extractor is not None:
        import numpy as np
        if not features:
            raise RuntimeError("No drugs were encoded; coverage report was saved, no fake features emitted")
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix+'.tmp')
        with temporary.open('wb') as f:
            np.savez(f, ids=np.asarray(successful), features=np.stack(features).astype(np.float32))
        temporary.replace(output)
    print(json.dumps({k:v for k,v in report.items() if k!='rows'}, indent=2))


if __name__ == "__main__":
    main()
