"""Exact offline token ordering for the released Uni-Mol3 molecular vocabulary.

The author's SimpleTokenizer rebuilds the saved legacy TorchText vocabulary
with special tokens first, then appends task tokens. This small adapter follows
that ordering without requiring an obsolete TorchText binary or rebuilding a
vocabulary from the downstream drugs. It never downloads a vocabulary.
"""
from collections import Counter
import io
import pickle
import re
import zipfile


SPECIALS = ["<s>", "</s>", "<unk>", "<pad>", "<mask>"]
TASK_PREFIXES = ["Yield:", "Product:", "Fill-Mask:", "Classification:", "Reagents:", "Reactants:"]
TOKEN_PATTERN = re.compile(r"(</\d{4}])|(.)", re.DOTALL)


class _VocabData:
    pass


class _VocabUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {("torchtext.vocab", "Vocab"): _VocabData,
                   ("collections", "Counter"): Counter}
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"Unsupported vocabulary object: {module}.{name}")
        return allowed[module, name]


class UniMol3Vocabulary:
    """Released SimpleTokenizer, for unmasked single-molecule inference only."""

    def __init__(self, path):
        with zipfile.ZipFile(path) as archive:
            members = [n for n in archive.namelist() if n.endswith("/data.pkl")]
            if len(members) != 1:
                raise ValueError("Expected one data.pkl in the original vocabulary")
            data = _VocabUnpickler(io.BytesIO(archive.read(members[0]))).load()
        if not isinstance(data, _VocabData) or not isinstance(data.freqs, Counter):
            raise ValueError("Expected the released legacy TorchText vocabulary")
        if any(not isinstance(k, str) or not isinstance(v, int) or v < 0
               for k, v in data.freqs.items()):
            raise ValueError("Invalid vocabulary frequency table")
        # SimpleTokenizer(max_size=100), MolTokenizer.create_vocab passes 94;
        # merge_vocabs appends 1024 code symbols to its five special tokens.
        # Legacy TorchText adds the specials count to max_size, giving 94.
        specials = SPECIALS + [f"</{i:04d}]" for i in range(1024)]
        counts = data.freqs.copy()
        for token in specials:
            counts.pop(token, None)
        words = sorted(counts.items(), key=lambda item: item[0])
        words.sort(key=lambda item: item[1], reverse=True)
        tokens = list(specials)
        for token, count in words:
            if count < 1 or len(tokens) == 94:
                break
            tokens.append(token)
        self.base_size = len(tokens)
        # The author's add_tokens(..., special_tokens=True) appends only new
        # entries; '>' already occurs in the molecular character vocabulary.
        for token in [f"<extra_token_{i}>" for i in range(9)] + TASK_PREFIXES + [">"]:
            if token not in tokens:
                tokens.append(token)
        if len(tokens) != len(set(tokens)):
            raise ValueError("Duplicate vocabulary tokens")
        self.tokens = tokens
        self.ids = {token: index for index, token in enumerate(tokens)}
        self.pad_id = self.ids["<pad>"]
        self.bos_id = self.ids["<s>"]
        self.eos_id = self.ids["</s>"]
        self.unk_id = self.ids["<unk>"]

    def __len__(self):
        return len(self.tokens)

    def encode(self, smiles_3d, max_length=400):
        pieces = [a or b for a, b in TOKEN_PATTERN.findall(smiles_3d)]
        if "".join(pieces) != smiles_3d:
            raise ValueError("3D-SMILES tokenization was not lossless")
        # Author LineByLineTextDataset uses Fill-Mask: + smiles_3d. Its
        # build_inputs_with_special_tokens adds neither BOS nor EOS.
        pieces = ["Fill-Mask:"] + pieces
        if len(pieces) > max_length:
            raise ValueError(f"t5_sequence_too_long:{len(pieces)}>{max_length}")
        unknown = sorted(set(pieces) - self.ids.keys())
        if unknown:
            raise ValueError("unknown_vocabulary_tokens:" + repr(unknown))
        return [self.ids[token] for token in pieces]
