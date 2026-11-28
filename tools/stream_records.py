"""Bounded-memory identities and tolerant JSONL iteration for immutable logs."""
from pathlib import Path
import hashlib
import json


def file_identity(path):
    digest=hashlib.sha256();size=0
    with Path(path).open('rb') as source:
        while chunk:=source.read(1024*1024):digest.update(chunk);size+=len(chunk)
    return dict(sha256=digest.hexdigest(),bytes=size)


def iter_records(path,stats=None,max_record_bytes=1024*1024):
    if max_record_bytes<1:raise ValueError('record byte limit must be positive')
    with Path(path).open('rb') as source:
        while line:=source.readline(max_record_bytes+1):
            if len(line)>max_record_bytes:
                if stats is not None:stats['oversized_lines']=stats.get('oversized_lines',0)+1
                while line and not line.endswith(b'\n'):line=source.readline(65536)
                continue
            try:row=json.loads(line)
            except (ValueError,UnicodeError):
                if stats is not None:stats['partial_lines']=stats.get('partial_lines',0)+1
                continue
            if isinstance(row,dict):yield row

