# SPDX-License-Identifier: Apache-2.0
"""Framed KV blocks for the Metal filesystem tier.

Atomic rename keeps partial writes out of readers' view. We skip fsync for
this recomputable cache. The length and CRC32 checks detect data lost in a
crash so the tier can discard the block and recompute it.
"""

import os
import struct
import threading
import zlib
from collections.abc import Iterator
from contextlib import suppress

_MAGIC = b"VMKV"
FORMAT_VERSION = 1
_HEADER = struct.Struct("<4sHHQI12s")
HEADER_BYTES = _HEADER.size
_RESERVED = bytes(12)
_local = threading.local()


class CorruptBlockError(OSError):
    """A block failed its size, header or checksum check."""


def _blocks(
    paths: list[str], view: memoryview, offsets: list[int], size: int
) -> Iterator[tuple[str, memoryview]]:
    data = view.cast("B")
    # Slicing silently clips out-of-bounds offsets. Check the entire batch first.
    for offset in offsets:
        if not 0 <= offset <= offset + size <= len(data):
            raise ValueError(
                f"block offset {offset} (size {size}) is out of bounds "
                f"for a buffer of size {len(data)}"
            )
    for path, offset in zip(paths, offsets, strict=True):
        yield path, data[offset : offset + size]


def _write_frame(fd: int, payload: memoryview) -> None:
    header = _HEADER.pack(
        _MAGIC,
        FORMAT_VERSION,
        HEADER_BYTES,
        len(payload),
        zlib.crc32(payload),
        _RESERVED,
    )
    written = 0
    while written < HEADER_BYTES + len(payload):
        if written < HEADER_BYTES:
            buffers = [header[written:], payload]
        else:
            buffers = [payload[written - HEADER_BYTES :]]
        count = os.writev(fd, buffers)
        if not count:
            raise OSError("KV block write made no progress")
        written += count


def store_blocks(
    paths: list[str], view: memoryview, offsets: list[int], size: int
) -> None:
    """Publish each block atomically, skipping existing content hashes."""
    if not hasattr(_local, "suffix"):
        _local.suffix = f"_{os.urandom(8).hex()}.tmp"
    for path, payload in _blocks(paths, view, offsets, size):
        if os.path.exists(path):
            continue
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = f"{path}{_local.suffix}"
        fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        published = False
        try:
            try:
                _write_frame(fd, payload)
            finally:
                os.close(fd)
            # Another writer may have published the same hash first.
            with suppress(FileExistsError):
                os.replace(tmp, path)
                published = True
        finally:
            if not published:
                with suppress(OSError):
                    os.remove(tmp)


def _read_frame(path: str, payload: memoryview) -> None:
    expected = HEADER_BYTES + len(payload)
    header = bytearray(HEADER_BYTES)
    fd = os.open(path, os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        if size != expected:
            raise CorruptBlockError(f"expected {expected} bytes, found {size}")
        count = os.readv(fd, [header, payload])
        if count != expected:
            raise CorruptBlockError(
                f"short read: expected {expected} bytes, got {count}"
            )
    finally:
        os.close(fd)

    magic, version, header_len, payload_len, crc, reserved = _HEADER.unpack(header)
    if magic != _MAGIC:
        raise CorruptBlockError("invalid magic")
    if version != FORMAT_VERSION:
        raise CorruptBlockError(f"unsupported version {version}")
    if header_len != HEADER_BYTES:
        raise CorruptBlockError(f"invalid header length {header_len}")
    if payload_len != len(payload):
        raise CorruptBlockError(f"invalid payload length {payload_len}")
    if reserved != _RESERVED:
        raise CorruptBlockError("nonzero reserved bytes")
    if zlib.crc32(payload) != crc:
        raise CorruptBlockError("CRC32 mismatch")


def load_blocks(
    paths: list[str], view: memoryview, offsets: list[int], size: int
) -> None:
    """Read directly into the pool. On failure, report the verified prefix."""
    for i, (path, payload) in enumerate(_blocks(paths, view, offsets, size)):
        try:
            _read_frame(path, payload)
        except OSError as exc:
            exc.num_succeeded = i  # type: ignore[attr-defined]
            if isinstance(exc, CorruptBlockError):
                with suppress(OSError):
                    os.remove(path)
            raise
