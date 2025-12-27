import sentencepiece as spm
from dataclasses import dataclass
from typing import List, Optional

@dataclass
class SpecialTokens:
    pad: str = "<pad>"
    unk: str = "<unk>"
    bos: str = "<bos>"
    eos: str = "<eos>"

class SentencePieceTokenizer:
    """
    Thin wrapper around SentencePiece with explicit special token IDs.

    We train SPM with:
      --pad_id=0 --unk_id=1 --bos_id=2 --eos_id=3
    so these IDs are fixed and consistent across src/tgt.
    """
    def __init__(self, model_path: str):
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(model_path)
        self.pad_id = self.sp.pad_id()
        self.unk_id = self.sp.unk_id()
        self.bos_id = self.sp.bos_id()
        self.eos_id = self.sp.eos_id()
        if min(self.pad_id, self.unk_id, self.bos_id, self.eos_id) < 0:
            raise ValueError(
                "Your SentencePiece model does not define pad/unk/bos/eos IDs. "
                "Re-train with train_spm.py in scripts/."
            )

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = True) -> List[int]:
        ids = self.sp.encode(text, out_type=int)
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: List[int], remove_special: bool = True) -> str:
        if remove_special:
            ids = [i for i in ids if i not in (self.pad_id, self.bos_id, self.eos_id)]
        return self.sp.decode(ids)

    def vocab_size(self) -> int:
        return self.sp.get_piece_size()
