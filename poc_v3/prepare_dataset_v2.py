"""Build 65,536-vocab (64K) low-Cyrillic-fertility tokenizer & parallel 25-30B pretrain shards on Modal.

Mix profile (35% EN / 35% RU / 30% Code+Logic):
  - 35% EN: fineweb-edu-dedup + cosmopedia-v2 + fineweb-edu
  - 35% RU: FineWeb2-HQ / fineweb-2 (rus_Cyrl) + RuHeritage literature + ru-text-corpus
  - 30% Code & Logic: python-edu + the-stack-smol-xl + finemath + codeparrot-clean

Usage:
  modal run poc_v3/prepare_dataset_v2.py --stage tokenizer
  modal run --detach poc_v3/prepare_dataset_v2.py --stage shards --target-tokens 25000000000 --workers 16
"""

from pathlib import Path

import modal

app = modal.App("flashlm-dataset-v2")
vol = modal.Volume.from_name("flashmoe-poc-data", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("datasets>=2.20.0", "tokenizers>=0.20.0", "numpy>=1.26.0", "huggingface_hub")
)

VOCAB_SIZE = 65536
SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|pad|>",
    "<|think|>",
    "</|think|>",
    "<|effort_min|>",
    "<|effort_low|>",
    "<|effort_med|>",
    "<|effort_high|>",
    "<|effort_max|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|tool_call|>",
    "</|tool_call|>",
    "<|tool_response|>",
    "</|tool_response|>",
    "<|image|>",
]

SLOP_MARKERS = (
    "as an ai language model",
    "in today's fast-paced world",
    "let's delve into",
    "it is worth noting that",
    "как языковая модель искусственного интеллекта",
    "в современном быстро меняющемся мире",
)


def _is_valid_text(txt: str) -> bool:
    if not txt or len(txt) < 80:
        return False
    low = txt[:1500].lower()
    return not any(m in low for m in SLOP_MARKERS)


def _safe_stream(repo: str, name: str | None = None, split: str = "train"):
    from datasets import load_dataset

    kwargs = {"split": split, "streaming": True}
    if name is not None:
        return load_dataset(repo, name=name, **kwargs)
    return load_dataset(repo, **kwargs)


def _extract_text(row: dict) -> str:
    return (
        row.get("text")
        or row.get("content")
        or row.get("code")
        or row.get("prompt", "") + "\n" + row.get("completion", "")
        or ""
    ).strip()


def _make_source_iterators(worker_id: int = 0, num_workers: int = 1):
    """Build interleaved EN / RU / Code streaming iterators sharded by worker_id."""
    def _wrap(repo: str, name: str | None = None, weight: int = 1):
        try:
            ds = _safe_stream(repo, name=name)
            if num_workers > 1 and hasattr(ds, "shard"):
                ds = ds.shard(num_shards=num_workers, index=worker_id)
            return iter(ds), weight
        except Exception as e:
            print(f"[w={worker_id}] warn: failed to load {repo} ({name}): {e}")
            return None

    en_sources = list(filter(None, [
        _wrap("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", 3),
        _wrap("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", 2),
        _wrap("HuggingFaceFW/fineweb-edu", "sample-100BT", 2),
    ]))
    ru_sources = list(filter(None, [
        _wrap("epfml/FineWeb2-HQ", "rus_Cyrl", 2),
        _wrap("PotatoHD/ru-text-corpus", None, 2),
        _wrap("zait-ai/RuHeritage-Corpus", None, 1),
        _wrap("HuggingFaceFW/fineweb-2", "rus_Cyrl", 2),
    ]))
    code_sources = list(filter(None, [
        _wrap("HuggingFaceTB/smollm-corpus", "python-edu", 2),
        _wrap("bigcode/the-stack-smol-xl", None, 2),
        _wrap("HuggingFaceTB/finemath", "finemath-4plus", 1),
        _wrap("codeparrot/codeparrot-clean", None, 1),
    ]))
    return en_sources, ru_sources, code_sources


def _iter_mix(pattern: list[str], max_docs: int, worker_id: int = 0, num_workers: int = 1):
    en_s, ru_s, code_s = _make_source_iterators(worker_id, num_workers)
    pools = {"en": en_s, "ru": ru_s, "code": code_s}
    idx = {"en": 0, "ru": 0, "code": 0}
    yielded = 0
    while yielded < max_docs and any(pools.values()):
        for kind in pattern:
            pool = pools[kind]
            if not pool:
                continue
            it, _ = pool[idx[kind] % len(pool)]
            idx[kind] += 1
            try:
                txt = _extract_text(next(it))
                if _is_valid_text(txt):
                    yield txt
                    yielded += 1
                    if yielded >= max_docs:
                        return
            except StopIteration:
                pools[kind].pop((idx[kind] - 1) % len(pool))
            except Exception:
                continue


@app.function(image=image, cpu=8, memory=16384, timeout=7200, volumes={"/data": vol})
def train_tokenizer_64k():
    """Train a 65,536 ByteLevel BPE tokenizer balanced for low Cyrillic fertility."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok_path = Path("/data/tokenizer_64k.json")
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
    )
    # Balanced 35% RU / 35% EN / 30% Code across 90k docs
    pattern = ["ru"] * 7 + ["en"] * 7 + ["code"] * 6
    tokenizer.train_from_iterator(_iter_mix(pattern, max_docs=90_000), trainer=trainer)
    tokenizer.save(str(tok_path))
    vol.commit()

    en_sample = (
        "The encoder compresses long context into a compact key-value memory while the decoder reasons step by step. " * 10
    )
    ru_sample = (
        "Энкодер сжимает длинный контекст в компактную память, а декодер шаг за шагом формулирует связный ответ. " * 10
    )
    en_ids = tokenizer.encode(en_sample).ids
    ru_ids = tokenizer.encode(ru_sample).ids
    print(f"Saved {tok_path} (vocab={tokenizer.get_vocab_size()})")
    print(f"Fertility EN: {len(en_sample) / len(en_ids):.2f} chars/tok ({len(en_ids)} toks)")
    print(f"Fertility RU: {len(ru_sample) / len(ru_ids):.2f} chars/tok ({len(ru_ids)} toks)")


@app.function(image=image, cpu=4, memory=8192, timeout=14400, volumes={"/data": vol})
def build_worker_shards(
    worker_id: int,
    num_workers: int,
    tokens_per_worker: int,
    shard_tokens: int = 100_000_000,
    out_subdir: str = "shards_v2_64k",
):
    """Stream and tokenize worker slice into uint16 shards on Modal Volume."""
    import numpy as np
    from tokenizers import Tokenizer

    tok_path = Path("/data/tokenizer_64k.json")
    tokenizer = Tokenizer.from_file(str(tok_path))
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    out_dir = Path("/data") / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 35% EN / 35% RU / 30% Code+Logic (7 + 7 + 6 = 20)
    pattern = ["en"] * 7 + ["ru"] * 7 + ["code"] * 6
    buf: list[int] = []
    batch: list[str] = []
    shard_idx = 0
    total = 0

    def flush(arr_list: list[int], idx: int):
        arr = np.array(arr_list, dtype=np.uint16)
        p = out_dir / f"shard_w{worker_id:02d}_{idx:03d}.bin"
        arr.tofile(p)
        vol.commit()
        print(f"[w={worker_id}] wrote {p.name} ({len(arr):,} tok)")

    for txt in _iter_mix(pattern, max_docs=20_000_000, worker_id=worker_id, num_workers=num_workers):
        batch.append(txt)
        if len(batch) < 256:
            continue
        for enc in tokenizer.encode_batch(batch):
            buf.extend(enc.ids)
            buf.append(eos_id)
            total += len(enc.ids) + 1
        batch.clear()
        while len(buf) >= shard_tokens:
            flush(buf[:shard_tokens], shard_idx)
            buf = buf[shard_tokens:]
            shard_idx += 1
        if total >= tokens_per_worker:
            break

    if buf:
        flush(buf, shard_idx)
    print(f"[w={worker_id}] DONE total={total:,} tokens")
    return total


@app.local_entrypoint()
def main(
    stage: str = "tokenizer",
    target_tokens: int = 25_000_000_000,
    workers: int = 16,
    out_subdir: str = "shards_v2_64k",
):
    if stage == "tokenizer":
        train_tokenizer_64k.remote()
    elif stage == "shards":
        per_w = target_tokens // workers
        args = [(w, workers, per_w, 100_000_000, out_subdir) for w in range(workers)]
        totals = list(build_worker_shards.starmap(args))
        print(f"All {workers} workers complete: {sum(totals):,} total tokens in /data/{out_subdir}")
    else:
        raise ValueError(f"Unknown stage '{stage}' (use 'tokenizer' or 'shards')")
