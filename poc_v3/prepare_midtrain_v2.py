"""Build 3B-token Mid-training & Long-Context shards on Modal (45% Wiki EN+RU / 35% Code+Math / 20% Classic Literature & Long Docs).

Usage:
  python3 -m modal run --detach poc_v3/prepare_midtrain_v2.py --target-tokens 3000000000 --workers 16
"""

from pathlib import Path

import modal

app = modal.App("flashlm-midtrain-dataset")
vol = modal.Volume.from_name("flashmoe-poc-data", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("datasets>=2.20.0", "tokenizers>=0.20.0", "numpy>=1.26.0", "huggingface_hub")
)

SLOP_MARKERS = (
    "as an ai language model",
    "in today's fast-paced world",
    "let's delve into",
    "it is worth noting that",
    "как языковая модель искусственного интеллекта",
    "в современном быстро меняющемся мире",
)


def _is_valid_text(txt: str, min_len: int = 120) -> bool:
    if not txt or len(txt) < min_len:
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
    title = row.get("title", "")
    body = (
        row.get("text")
        or row.get("content")
        or row.get("code")
        or (row.get("prompt", "") + "\n" + row.get("completion", "")).strip()
        or ""
    ).strip()
    if title and body and not body.startswith(title):
        return f"{title}\n\n{body}"
    return body


def _make_midtrain_iterators(worker_id: int = 0, num_workers: int = 1):
    """Build interleaved Wiki (EN+RU) / Code+Math / Long Books & Docs iterators."""
    import itertools

    def _wrap(repo: str, name: str | None = None, weight: int = 1, split: str = "train"):
        try:
            ds = _safe_stream(repo, name=name, split=split)
            if num_workers > 1:
                n_shards = getattr(ds, "n_shards", 0)
                if hasattr(ds, "shard") and n_shards >= num_workers:
                    ds = ds.shard(num_shards=num_workers, index=worker_id)
                else:
                    return itertools.islice(iter(ds), worker_id, None, num_workers), weight
            return iter(ds), weight
        except Exception as e:
            print(f"[w={worker_id}] warn: failed to load {repo} ({name}): {e}")
            return None

    wiki_sources = list(filter(None, [
        _wrap("wikimedia/wikipedia", "20231101.en", 3),
        _wrap("wikimedia/wikipedia", "20231101.ru", 2),
    ]))
    code_sources = list(filter(None, [
        _wrap("HuggingFaceTB/smollm-corpus", "python-edu", 2),
        _wrap("bigcode/the-stack-smol-xl", None, 2),
        _wrap("HuggingFaceTB/finemath", "finemath-4plus", 2),
    ]))
    long_sources = list(filter(None, [
        _wrap("zait-ai/RuHeritage-Corpus", None, 2),  # Russian classic literature (Tolstoy, etc.)
        _wrap("emozilla/pg19-test", None, 1, split="test"),  # Long classic English books
        _wrap("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", 1),
    ]))
    return wiki_sources, code_sources, long_sources


def _iter_mix(pattern: list[str], max_docs: int, worker_id: int = 0, num_workers: int = 1):
    wiki_s, code_s, long_s = _make_midtrain_iterators(worker_id, num_workers)
    pools = {"wiki": wiki_s, "code": code_s, "long": long_s}
    idx = {"wiki": 0, "code": 0, "long": 0}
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
                if _is_valid_text(txt, min_len=200 if kind == "long" else 120):
                    yield txt
                    yielded += 1
                    if yielded >= max_docs:
                        return
            except StopIteration:
                pools[kind].pop((idx[kind] - 1) % len(pool))
            except Exception:
                continue


@app.function(image=image, cpu=4, memory=8192, timeout=14400, volumes={"/data": vol})
def build_worker_shards(
    worker_id: int,
    num_workers: int,
    tokens_per_worker: int,
    shard_tokens: int = 100_000_000,
    out_subdir: str = "shards_midtrain_64k",
):
    """Stream and tokenize mid-training mix into uint16 shards on Modal Volume."""
    import numpy as np
    from tokenizers import Tokenizer

    tok_path = Path("/data/tokenizer_64k.json")
    tokenizer = Tokenizer.from_file(str(tok_path))
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    out_dir = Path("/data") / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 45% Wiki (EN+RU) / 35% Code+Math / 20% Long Books & Literature (9 + 7 + 4 = 20)
    pattern = ["wiki"] * 9 + ["code"] * 7 + ["long"] * 4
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

    for txt in _iter_mix(pattern, max_docs=10_000_000, worker_id=worker_id, num_workers=num_workers):
        batch.append(txt)
        if len(batch) < 128:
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
    target_tokens: int = 3_000_000_000,
    workers: int = 16,
    out_subdir: str = "shards_midtrain_64k",
):
    per_w = target_tokens // workers
    args = [(w, workers, per_w, 100_000_000, out_subdir) for w in range(workers)]
    totals = list(build_worker_shards.starmap(args))
    print(f"All {workers} workers complete: {sum(totals):,} total tokens in /data/{out_subdir}")
