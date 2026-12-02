"""Build a 49,152-vocab RU+EN+Code BPE tokenizer and packed uint16 token shards on Modal Volume.

Runs on cheap CPU workers (~$0.10-$0.30 total) before touching H100 GPUs.
Usage:
  modal run poc_v3/prepare_dataset.py --target-tokens 100000000   # 100M smoke test
  modal run poc_v3/prepare_dataset.py --target-tokens 1600000000  # 1.6B full PoC shards
"""

import os
from pathlib import Path

import modal

app = modal.App("flashmoe-v3-dataset")
vol = modal.Volume.from_name("flashmoe-poc-data", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("datasets>=2.20.0", "tokenizers>=0.20.0", "numpy>=1.26.0", "huggingface_hub")
)

VOCAB_SIZE = 49152
SPECIAL_TOKENS = ["<|endoftext|>", "<|pad|>", "<|think|>", "</|think|>"]
SLOP_MARKERS = (
    "as an ai language model",
    "in today's fast-paced world",
    "let's delve into",
    "it is worth noting that",
    "как языковая модель искусственного интеллекта",
    "в современном быстро меняющемся мире",
)


def is_slop(txt: str) -> bool:
    low = txt[:1500].lower()
    return any(m in low for m in SLOP_MARKERS)


def iter_mixed_texts(max_docs_per_source: int = 500_000, mode: str = "mixed"):
    from datasets import load_dataset

    # Open, ungated Parquet sources (datasets >= 5.x does not run legacy .py scripts)
    ds_en = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    ds_ru = load_dataset("HuggingFaceFW/fineweb-2", name="rus_Cyrl", split="train", streaming=True)
    it_en = iter(ds_en)
    it_ru = iter(ds_ru)
    it_code = None
    if mode == "lang":
        # Pure language (60% EN, 40% RU, 0% Code)
        pattern = ["en"] * 6 + ["ru"] * 4
    else:
        try:
            ds_code = load_dataset("bigcode/the-stack-smol-xl", split="train", streaming=True)
        except Exception:
            ds_code = load_dataset("codeparrot/codeparrot-clean", split="train", streaming=True)
        it_code = iter(ds_code)
        # 20-doc cycle: 8 EN (40%), 9 Code (45%), 3 RU (15%)
        pattern = ["en"] * 8 + ["code"] * 9 + ["ru"] * 3

    count = 0
    while count < max_docs_per_source:
        for src in pattern:
            try:
                if src == "en":
                    row = next(it_en)
                    txt = row.get("text", "")
                elif src == "code":
                    row = next(it_code)
                    txt = row.get("content") or row.get("code") or row.get("text") or ""
                else:
                    row = next(it_ru)
                    txt = row.get("text", "")
                if txt and len(txt) >= 64 and not is_slop(txt):
                    yield txt
                    count += 1
            except StopIteration:
                return


@app.function(image=image, cpu=8, memory=16384, timeout=7200, volumes={"/data": vol})
def build_shards(
    target_tokens: int = 100_000_000,
    shard_tokens: int = 50_000_000,
    mode: str = "mixed",
    out_subdir: str = "shards",
):
    import numpy as np
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    out_dir = Path("/data") / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = Path("/data/tokenizer_49k.json")

    if not tok_path.exists():
        print("Training 49,152-vocab RU+EN+Code ByteLevel BPE tokenizer...")
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=VOCAB_SIZE,
            min_frequency=2,
            special_tokens=SPECIAL_TOKENS,
        )
        # Train on ~50k mixed docs (~80-120MB text)
        tokenizer.train_from_iterator(iter_mixed_texts(50_000), trainer=trainer)
        tokenizer.save(str(tok_path))
        vol.commit()
        print(f"Saved tokenizer to {tok_path} (vocab={tokenizer.get_vocab_size()})")
    else:
        tokenizer = Tokenizer.from_file(str(tok_path))
        print(f"Loaded existing tokenizer from {tok_path} (vocab={tokenizer.get_vocab_size()})")

    eos_id = tokenizer.token_to_id("<|endoftext|>")
    buf = []
    shard_idx = 0
    total = 0

    def flush_shard(arr_list, idx):
        arr = np.array(arr_list, dtype=np.uint16)
        path = out_dir / f"shard_{idx:03d}.bin"
        arr.tofile(path)
        print(f"Wrote {path} ({len(arr):,} tokens, {path.stat().st_size / 1e6:.1f} MB)")

    batch_texts = []
    for txt in iter_mixed_texts(5_000_000, mode=mode):
        batch_texts.append(txt)
        if len(batch_texts) < 256:
            continue
        encs = tokenizer.encode_batch(batch_texts)
        batch_texts.clear()
        for enc in encs:
            buf.extend(enc.ids)
            buf.append(eos_id)
            total += len(enc.ids) + 1
        while len(buf) >= shard_tokens:
            flush_shard(buf[:shard_tokens], shard_idx)
            buf = buf[shard_tokens:]
            shard_idx += 1
            vol.commit()
        if total >= target_tokens:
            break

    if buf and total < target_tokens + shard_tokens:
        flush_shard(buf, shard_idx)
        vol.commit()
    print(f"Dataset build complete: {total:,} total tokens across {shard_idx + 1} shards.")


@app.local_entrypoint()
def main(target_tokens: int = 100_000_000, mode: str = "mixed", out_subdir: str = "shards"):
    build_shards.remote(target_tokens=target_tokens, mode=mode, out_subdir=out_subdir)
