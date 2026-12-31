# SPDX-License-Identifier: Apache-2.0
"""Framed KV blocks for the Metal filesystem tier.

Atomic rename keeps partial writes out of readers' view. We skip fsync for
this recomputable cache. The length and CRC32 checks detect data lost in a
crash so the tier can discard the block and recompute it.
"""

import fcntl
import os
import struct
import threading
import zlib
from collections.abc import Iterator
from contextlib import suppress

_MAGIC = b"VMKV"
FORMAT_VERSION = 2
# A v3 terminal page carries its private draft window before the target
# payload. Parent links and optional history never share a frame.
_DRAFT_VERSION = 3
_DRAFT_SIZE = struct.Struct("<Q3x")
# v2 uses the first reserved byte of v1 for the trailing parent hash length.
_HEADER = struct.Struct("<4sHHQIB11s")
HEADER_BYTES = _HEADER.size
_RESERVED = bytes(11)
_MAX_PARENT_BYTES = 255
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


def _write_frame(fd: int, payload: memoryview, parent: bytes, trailer=()) -> None:
    header_len = HEADER_BYTES + len(parent)
    extra = sum(map(len, trailer))
    if extra and parent:
        raise ValueError("Draft history requires a terminal state page")
    crc = 0
    for part in trailer:
        crc = zlib.crc32(part, crc)
    header = _HEADER.pack(
        _MAGIC,
        _DRAFT_VERSION if extra else FORMAT_VERSION,
        header_len,
        len(payload) + extra,
        zlib.crc32(payload, crc),
        len(parent),
        _DRAFT_SIZE.pack(extra) if extra else _RESERVED,
    )
    buffers = [header + parent, *trailer, payload]
    while buffers:
        count = os.writev(fd, buffers)
        if not count:
            raise OSError("KV block write made no progress")
        while buffers and count >= len(buffers[0]):
            count -= len(buffers.pop(0))
        if count:
            buffers[0] = buffers[0][count:]


def store_blocks(
    paths: list[str],
    view: memoryview,
    offsets: list[int],
    size: int,
    parents: list[bytes | None] | None = None,
    streaming: bool = False,
    trailers=None,
) -> None:
    """Publish each block atomically, skipping existing content hashes."""
    if parents is None:
        parents = [None] * len(paths)
    if len(parents) != len(paths):
        raise ValueError("expected one parent per block")
    if any(parent and len(parent) > _MAX_PARENT_BYTES for parent in parents):
        raise ValueError("parent hash exceeds 255 bytes")
    if not hasattr(_local, "suffix"):
        _local.suffix = f"_{os.urandom(8).hex()}.tmp"
    blocks = _blocks(paths, view, offsets, size)
    for (path, payload), parent in zip(blocks, parents, strict=True):
        if os.path.exists(path):
            continue
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = f"{path}{_local.suffix}"
        fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        published = False
        try:
            try:
                if streaming and hasattr(fcntl, "F_NOCACHE"):
                    fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
                trailer = trailers.get(path, ()) if trailers else ()
                _write_frame(fd, payload, parent or b"", trailer)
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


def _parse_header(
    header: bytes | bytearray, file_size: int, *, extra: int = 0
) -> tuple[int, int]:
    """Validate the fixed header and return the full header length and CRC."""
    if len(header) < HEADER_BYTES:
        raise CorruptBlockError("truncated header")
    magic, version, header_len, payload_len, crc, parent_len, reserved = (
        _HEADER.unpack_from(header)
    )
    if magic != _MAGIC:
        raise CorruptBlockError("invalid magic")
    if extra:
        if (
            version != _DRAFT_VERSION
            or parent_len
            or reserved != _DRAFT_SIZE.pack(extra)
        ):
            raise CorruptBlockError("invalid draft history size or version")
    elif version not in (1, FORMAT_VERSION):
        raise CorruptBlockError(f"unsupported version {version}")
    elif reserved != _RESERVED or (version == 1 and parent_len):
        raise CorruptBlockError("nonzero reserved bytes")
    if header_len != HEADER_BYTES + parent_len:
        raise CorruptBlockError(f"invalid header length {header_len}")
    if file_size != header_len + payload_len:
        raise CorruptBlockError(
            f"expected {header_len + payload_len} bytes, found {file_size}"
        )
    return header_len, crc


def read_parent(path: str) -> bytes | None:
    """Read only the header. Leave corrupt files for load-time verification."""
    with open(path, "rb", buffering=0) as file:
        fd = file.fileno()
        try:
            header_len, _ = _parse_header(
                os.pread(fd, HEADER_BYTES, 0), os.fstat(fd).st_size
            )
        except CorruptBlockError:
            return None
        parent_len = header_len - HEADER_BYTES
        if not parent_len:
            return None
        parent = os.pread(fd, parent_len, HEADER_BYTES)
        return parent if len(parent) == parent_len else None


def _read_frame(
    path: str, payload: memoryview, *, streaming: bool = False, max_extra: int = 0
) -> bytearray | None:
    fd = os.open(path, os.O_RDONLY)
    try:
        if streaming and hasattr(fcntl, "F_NOCACHE"):
            fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
        size = os.fstat(fd).st_size
        # Infer the header size for a single readv, then verify it below.
        prefix_size = size - len(payload) - HEADER_BYTES
        if not 0 <= prefix_size <= max(_MAX_PARENT_BYTES, max_extra):
            raise CorruptBlockError(f"invalid file size {size}")
        header = bytearray(HEADER_BYTES)
        prefix = bytearray(prefix_size) if prefix_size else None
        count = os.readv(fd, [header, prefix, payload] if prefix else [header, payload])
        if count != size:
            raise CorruptBlockError(f"short read: expected {size} bytes, got {count}")
    finally:
        os.close(fd)

    is_draft = _HEADER.unpack_from(header)[1] == _DRAFT_VERSION
    if is_draft and not 0 < prefix_size <= max_extra:
        raise CorruptBlockError("unexpected draft history")
    extra = prefix if is_draft else None
    n = prefix_size if is_draft else 0
    expected_header_len, crc = _parse_header(header, size, extra=n)
    if expected_header_len + n + len(payload) != size:
        raise CorruptBlockError("invalid payload length")
    actual = zlib.crc32(payload, zlib.crc32(extra) if extra else 0)
    if actual != crc:
        raise CorruptBlockError("CRC32 mismatch")
    return extra


def verify_file(path: str, size: int, *, max_extra: int = 0) -> str:
    """Validate before promotion in bounded scratch, retaining only a file reference."""
    scratch = getattr(_local, "scratch", None)
    if scratch is None or len(scratch) < size:
        scratch = _local.scratch = bytearray(size)
    read_page(path, memoryview(scratch)[:size], max_extra=max_extra)
    return path


def read_page(
    path: str, payload: memoryview, *, streaming: bool = True, max_extra: int = 0
) -> bytearray | None:
    """Read a frame and discard corrupt files on either restore path."""
    try:
        return _read_frame(path, payload, streaming=streaming, max_extra=max_extra)
    except CorruptBlockError:
        with suppress(OSError):
            os.remove(path)
        raise


def load_blocks(
    paths: list[str], view: memoryview, offsets: list[int], size: int
) -> None:
    """Read directly into the pool. On failure, report the verified prefix."""
    for i, (path, payload) in enumerate(_blocks(paths, view, offsets, size)):
        try:
            read_page(path, payload, streaming=False)
        except OSError as exc:
            exc.num_succeeded = i  # type: ignore[attr-defined]
            raise
