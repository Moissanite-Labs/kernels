"""Byte windows from Salesforce/wikitext, wikitext-2-raw-v1.

Snapshot b08601e04326c79dfdd32d625aee71d232d685c3 is bundled under data/.
"""
import hashlib
import io
import itertools
from pathlib import Path
import re
import torch

ROOT = Path(__file__).resolve().parent / 'data'
HASHES = {
    'train': 'e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7',
    'validation': '204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c',
    'test': '5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91',
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def articles(rows):
    docs = []
    for i, text in enumerate(rows):
        if (0 < i < len(rows)-1 and not rows[i-1] and not rows[i+1]
                and re.fullmatch(r'= [^=].*? =', text.strip())):
            docs.append([text.strip().casefold(), []])
        elif text:
            require(bool(docs), 'unassigned article content')
            docs[-1][1].append(text)
    return [(title, ''.join(body).encode('utf-8')) for title, body in docs]


def tensorize(rows):
    return torch.frombuffer(bytearray(b''.join(rows)), dtype=torch.uint8).view(len(rows), -1)


def corpus():
    import pyarrow.parquet as pq
    docs, proof, titles, bodies = {}, {}, {}, {}
    for split, expected in HASHES.items():
        path = ROOT / f'{split}-00000-of-00001.parquet'
        raw = path.read_bytes()
        require(digest(raw) == expected, f'bad corpus hash {split}')
        rows = pq.read_table(io.BytesIO(raw), columns=['text'], use_threads=False)['text'].to_pylist()
        items = articles(rows)
        docs[split] = [body for _, body in items]
        titles[split] = {title for title, _ in items}
        ids = [digest(b' '.join(body.lower().split())) for _, body in items]
        bodies[split] = set(ids)
        require(len(items) == len(titles[split]) == len(bodies[split]) ==
                (600 if split == 'train' else 60), f'bad article split {split}')
        proof[split] = dict(path='data/' + path.name, sha256=expected, rows=len(rows),
                            documents=len(items), body_bytes=sum(map(len, docs[split])),
                            ordered_body_ids_sha256=digest('\n'.join(ids).encode()))
    pairs = {}
    for a, b in itertools.combinations(HASHES, 2):
        counts = dict(titles=len(titles[a] & titles[b]), bodies=len(bodies[a] & bodies[b]))
        require(not any(counts.values()), 'overlapping articles')
        pairs[a+'_'+b] = counts
    # A 128-byte match contains a complete aligned 64-byte half of a training target.
    # Include the preceding context byte by also indexing offset zero.
    train = [b[i:i+129] for b in docs['train'] for i in range(0, len(b)-128, 128)]
    anchors = {b[i:i+64] for b in train for i in (0, 1, 64, 65)}
    held = {b[i:i+64] for split in ('validation', 'test') for b in docs[split]
            for i in range(len(b)-63) if b[i:i+64] in anchors}
    clean = [b for b in train if not any(b[i:i+64] in held for i in (0, 1, 64, 65))]
    val = [b[(len(b)-2049)//2: (len(b)-2049)//2+2049] for b in docs['validation']]
    require(all(len(b) == 2049 for b in val) and len(clean) > 60000, 'insufficient data')
    proof.update(overlap=pairs, excluded=len(train)-len(clean), train_windows=len(clean),
                 train_windows_sha256=digest(b''.join(clean)), validation_windows=len(val),
                 validation_windows_sha256=digest(b''.join(val)))
    require(proof['train_windows_sha256'] ==
            '2981e8f4f93244d532dd5f2f076822d4319d9815a8992713b68742952d42d647'
            and proof['validation_windows_sha256'] ==
            '7c508c189ad5912add44132c82a71d6260829cb5ab1f3082a0972784f0b4f2a7',
            'windows differ from the reference window set')
    return tensorize(clean), tensorize(val), proof


def generator(seed):
    return torch.Generator(device='cpu').manual_seed(seed)


def lm_stream(train, seed, steps, batch):
    """Supply identical training rows to every arm at a given seed."""
    ids = torch.randint(len(train), (steps, batch), generator=generator(seed))
    return train[ids].long()
