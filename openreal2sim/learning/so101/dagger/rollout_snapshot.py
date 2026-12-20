"""Shared diagnostic snapshot hash; no simulation imports in dataset workers."""
import hashlib


def snapshot_digest(values):
    h=hashlib.sha256()
    for k,v in sorted(values.items()):
        h.update(k.encode());h.update(str(v.shape).encode());h.update(v.tobytes())
    return h.hexdigest()
