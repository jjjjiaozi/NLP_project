import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional, Iterable

import torch
from torch.utils.data import Dataset, DataLoader, Sampler

from .tokenization import SentencePieceTokenizer


def _extract_pair(obj: Dict[str, Any]) -> Tuple[str, str]:
    """
    Try common field names for parallel corpora.
    Adjust here if your jsonl uses different keys.
    """
    # Most common
    for s_key, t_key in [
        ("zh", "en"),
        ("source", "target"),
        ("src", "tgt"),
        ("chinese", "english"),
        ("cn", "en"),
    ]:
        if s_key in obj and t_key in obj:
            return str(obj[s_key]), str(obj[t_key])

    # Fallback: try first two string-ish fields
    str_fields = [v for v in obj.values() if isinstance(v, str)]
    if len(str_fields) >= 2:
        return str_fields[0], str_fields[1]
    raise KeyError(f"Cannot find source/target fields in json: keys={list(obj.keys())}")


class JsonlParallelDataset(Dataset):
    def __init__(
        self,
        jsonl_path: str,
        sp_src: SentencePieceTokenizer,
        sp_tgt: SentencePieceTokenizer,
        max_len: int = 256,
    ):
        self.items: List[Tuple[List[int], List[int]]] = []
        self.raw: List[Tuple[str, str]] = []
        self.sp_src = sp_src
        self.sp_tgt = sp_tgt
        self.max_len = max_len

        path = Path(jsonl_path)
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                src, tgt = _extract_pair(obj)
                src_ids = sp_src.encode(src, add_bos=True, add_eos=True)
                tgt_ids = sp_tgt.encode(tgt, add_bos=True, add_eos=True)

                # Filter too long
                if len(src_ids) > max_len or len(tgt_ids) > max_len:
                    continue

                self.items.append((src_ids, tgt_ids))
                self.raw.append((src, tgt))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return {
            "src_ids": torch.tensor(self.items[idx][0], dtype=torch.long),
            "tgt_ids": torch.tensor(self.items[idx][1], dtype=torch.long),
        }


@dataclass
class Batch:
    src_ids: torch.Tensor        # (B, S)
    src_mask: torch.Tensor       # (B, S)  True=keep, False=pad
    tgt_inp: torch.Tensor        # (B, T-1) decoder input
    tgt_out: torch.Tensor        # (B, T-1) labels
    tgt_mask: torch.Tensor       # (B, T-1)


def collate_parallel(batch: List[Dict[str, torch.Tensor]], pad_id_src: int, pad_id_tgt: int) -> Batch:
    src_list = [b["src_ids"] for b in batch]
    tgt_list = [b["tgt_ids"] for b in batch]

    src_len = max(x.numel() for x in src_list)
    tgt_len = max(x.numel() for x in tgt_list)

    B = len(batch)
    src_ids = torch.full((B, src_len), pad_id_src, dtype=torch.long)
    tgt_ids = torch.full((B, tgt_len), pad_id_tgt, dtype=torch.long)

    for i, (s, t) in enumerate(zip(src_list, tgt_list)):
        src_ids[i, : s.numel()] = s
        tgt_ids[i, : t.numel()] = t

    src_mask = src_ids.ne(pad_id_src)

    # Teacher forcing format:
    # decoder input: [BOS, ... , token_{T-2}]
    # labels:        [..., token_{T-1}=EOS]
    tgt_inp = tgt_ids[:, :-1].contiguous()
    tgt_out = tgt_ids[:, 1:].contiguous()
    tgt_mask = tgt_out.ne(pad_id_tgt)

    return Batch(src_ids=src_ids, src_mask=src_mask, tgt_inp=tgt_inp, tgt_out=tgt_out, tgt_mask=tgt_mask)


class MaxTokensBatchSampler(Sampler[List[int]]):
    """
    Length-aware batching:
      - Sort indices by (src_len + tgt_len)
      - Form batches so that max_len_in_batch * batch_size <= max_tokens (approx)
    This is fast and good enough for a course project.
    """
    def __init__(self, dataset: JsonlParallelDataset, max_tokens: int, shuffle: bool = True, seed: int = 42):
        self.dataset = dataset
        self.max_tokens = max_tokens
        self.shuffle = shuffle
        self.seed = seed

        self.lengths = [len(s) + len(t) for (s, t) in dataset.items]
        self.indices = list(range(len(dataset)))

    def __iter__(self) -> Iterable[List[int]]:
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed)
            perm = torch.randperm(len(self.indices), generator=g).tolist()
            indices = [self.indices[i] for i in perm]
        else:
            indices = list(self.indices)

        # sort within big chunks to reduce padding, while keeping some randomness
        chunk_size = 2000
        batches: List[List[int]] = []
        for start in range(0, len(indices), chunk_size):
            chunk = indices[start : start + chunk_size]
            chunk.sort(key=lambda i: self.lengths[i])
            i = 0
            while i < len(chunk):
                # grow a batch
                max_len = self.lengths[chunk[i]]
                batch = [chunk[i]]
                i += 1
                while i < len(chunk):
                    cand = chunk[i]
                    new_max = max(max_len, self.lengths[cand])
                    # approximate tokens: batch_size * max_len
                    if (len(batch) + 1) * new_max > self.max_tokens:
                        break
                    batch.append(cand)
                    max_len = new_max
                    i += 1
                batches.append(batch)

        if self.shuffle:
            random = torch.randperm(len(batches), generator=torch.Generator().manual_seed(self.seed)).tolist()
            batches = [batches[i] for i in random]

        for b in batches:
            yield b

    def __len__(self) -> int:
        # Not exact; DataLoader doesn't strictly need it.
        return max(1, len(self.dataset) // 32)


def make_dataloader(
    dataset: JsonlParallelDataset,
    pad_id_src: int,
    pad_id_tgt: int,
    max_tokens: int,
    num_workers: int = 2,
    shuffle: bool = True,
) -> DataLoader:
    sampler = MaxTokensBatchSampler(dataset, max_tokens=max_tokens, shuffle=shuffle)
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=lambda b: collate_parallel(b, pad_id_src, pad_id_tgt),
    )
