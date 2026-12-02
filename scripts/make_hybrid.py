#!/usr/bin/env python3
"""Build a GGUF whose tensors come from two source files.

Usage: make_hybrid.py OUT A B PATTERN...
A is the default source; a tensor goes to B if its name matches any PATTERN
(substring match). Metadata/tensor table are taken from A.
"""
import re
import struct
import sys

ALIGN = 32


def align_up(v, a=ALIGN):
    return (v + a - 1) // a * a


def read_string(f):
    n, = struct.unpack('<Q', f.read(8))
    return f.read(n)


def read_value(f, ty):
    fmt = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f',
           7: '<?', 10: '<Q', 11: '<q', 12: '<d'}
    if ty in fmt:
        f.read(struct.calcsize(fmt[ty]))
    elif ty == 8:
        read_string(f)
    elif ty == 9:
        ety, = struct.unpack('<I', f.read(4))
        n, = struct.unpack('<Q', f.read(8))
        for _ in range(n):
            read_value(f, ety)
    else:
        raise ValueError(f'unknown KV type {ty}')


def parse(path):
    f = open(path, 'rb')
    assert f.read(4) == b'GGUF'
    ver, = struct.unpack('<I', f.read(4))
    nt, nkv = struct.unpack('<QQ', f.read(16))
    kv_start = f.tell()
    for _ in range(nkv):
        read_string(f)
        ty, = struct.unpack('<I', f.read(4))
        read_value(f, ty)
    kv_end = f.tell()
    tensors = []
    for _ in range(nt):
        name = read_string(f).decode()
        nd, = struct.unpack('<I', f.read(4))
        dims = [struct.unpack('<Q', f.read(8))[0] for _ in range(nd)]
        ty, = struct.unpack('<I', f.read(4))
        off, = struct.unpack('<Q', f.read(8))
        tensors.append((name, dims, ty, off))
    table_end = f.tell()
    data_off = align_up(table_end)
    f.seek(0, 2)
    file_len = f.tell()
    return dict(f=f, ver=ver, nt=nt, nkv=nkv, kv_start=kv_start, kv_end=kv_end,
                tensors=tensors, table_end=table_end, data_off=data_off,
                blob_len=file_len - data_off)


def main():
    out, pa, pb, *patterns = sys.argv[1:]
    a = parse(pa)
    b = parse(pb)
    b_by_name = {t[0]: t for t in b['tensors']}
    a_blob_start = None
    b_blob_start = None

    # Write header (placeholder for n_tensors/n_kv not needed: same as A).
    with open(out, 'wb') as o:
        o.write(b'GGUF')
        o.write(struct.pack('<I', a['ver']))
        o.write(struct.pack('<QQ', a['nt'], a['nkv']))
        a['f'].seek(a['kv_start'])
        o.write(a['f'].read(a['kv_end'] - a['kv_start']))
        entries = []
        for name, dims, ty, off in a['tensors']:
            src = b if any(re.search(p, name) for p in patterns) and name in b_by_name else a
            sname, sdims, sty, soff = src['tensors'][[t[0] for t in src['tensors']].index(name)] if src is b else (name, dims, ty, off)
            new_off = (0 if src is a else align_up(a['blob_len'])) + soff
            entries.append((new_off, name, sdims, sty))
        entries.sort()
        for new_off, name, sdims, sty in entries:
            o.write(struct.pack('<Q', len(name)))
            o.write(name.encode())
            o.write(struct.pack('<I', len(sdims)))
            for d in sdims:
                o.write(struct.pack('<Q', d))
            o.write(struct.pack('<I', sty))
            o.write(struct.pack('<Q', new_off))
        table_end = o.tell()
        data_off = align_up(table_end)
        o.write(b'\0' * (data_off - table_end))
        a_blob_start = o.tell()
        a['f'].seek(a['data_off'])
        remaining = a['blob_len']
        while remaining:
            chunk = a['f'].read(min(64 << 20, remaining))
            if not chunk:
                break
            o.write(chunk)
            remaining -= len(chunk)
        o.write(b'\0' * (align_up(o.tell()) - o.tell()))
        b_blob_start = o.tell()
        b['f'].seek(b['data_off'])
        remaining = b['blob_len']
        while remaining:
            chunk = b['f'].read(min(64 << 20, remaining))
            if not chunk:
                break
            o.write(chunk)
            remaining -= len(chunk)
    print(f'wrote {out}: A-blob@{a_blob_start}, B-blob@{b_blob_start}, '
          f'{sum(1 for t in a["tensors"] if any(re.search(p, t[0]) for p in patterns))} tensors from B')


if __name__ == '__main__':
    main()
