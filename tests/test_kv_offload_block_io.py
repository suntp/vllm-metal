# SPDX-License-Identifier: Apache-2.0
"""Framing, publication and partial reads of Metal KV block files."""

import os
import struct
import zlib
from pathlib import Path
from unittest.mock import patch

import pytest

from vllm_metal.v1.kv_offload.block_io import (
    FORMAT_VERSION,
    HEADER_BYTES,
    CorruptBlockError,
    load_blocks,
    read_parent,
    store_blocks,
)

PAYLOAD = b"data"
SIZE = len(PAYLOAD)


@pytest.fixture
def block(tmp_path: Path) -> Path:
    path = tmp_path / "group" / "block.bin"
    view = memoryview(b".." + PAYLOAD + b"..").cast("H", (2, 2))
    store_blocks([str(path)], view, [2], SIZE)
    return path


def _flip_bit(path: Path, offset: int) -> None:
    data = bytearray(path.read_bytes())
    data[offset] ^= 1
    path.write_bytes(data)


def test_round_trip_uses_byte_offsets(block: Path) -> None:
    data = bytearray(b"........")
    load_blocks([str(block)], memoryview(data).cast("H", (2, 2)), [1], SIZE)
    assert data == b"." + PAYLOAD + b"..."


def test_draft_window_is_atomic_with_the_target_page(block: Path) -> None:
    from vllm_metal.v1.kv_offload.block_io import read_page, verify_file

    draft = b"window"
    path = str(block.with_name("draft.bin"))
    store_blocks([path], memoryview(PAYLOAD), [0], SIZE, trailers={path: (draft,)})
    assert verify_file(path, SIZE, max_extra=len(draft)) == path
    dst = memoryview(bytearray(SIZE))
    assert read_page(path, dst, max_extra=len(draft)) == draft
    assert dst == PAYLOAD
    _flip_bit(Path(path), HEADER_BYTES)
    with pytest.raises(CorruptBlockError, match="CRC32"):
        verify_file(path, SIZE, max_extra=len(draft))
    assert not Path(path).exists() and block.exists()


def test_v2_parent_round_trip(tmp_path: Path) -> None:
    assert FORMAT_VERSION == 2 and HEADER_BYTES == 32
    paths = [str(tmp_path / f"{i}.bin") for i in range(2)]
    parent = bytes(range(32))
    store_blocks(paths, memoryview(PAYLOAD), [0, 0], SIZE, parents=[None, parent])
    for path, extension in zip(paths, (b"", parent), strict=True):
        header = struct.pack(
            "<4sHHQIB11x",
            b"VMKV",
            2,
            32 + len(extension),
            SIZE,
            zlib.crc32(PAYLOAD),
            len(extension),
        )
        assert Path(path).read_bytes() == header + extension + PAYLOAD
        assert read_parent(path) == (extension or None)
    data = bytearray(2 * SIZE)
    load_blocks(paths, memoryview(data), [0, SIZE], SIZE)
    assert data == PAYLOAD * 2


def test_v1_block_remains_readable(block: Path) -> None:
    header = struct.pack("<4sHHQI12x", b"VMKV", 1, 32, SIZE, zlib.crc32(PAYLOAD))
    block.write_bytes(header + PAYLOAD)
    assert read_parent(str(block)) is None
    data = bytearray(SIZE)
    load_blocks([str(block)], memoryview(data), [0], SIZE)
    assert data == PAYLOAD


@pytest.mark.parametrize(
    "offset",
    [4, 6, 8, 20, 21],
    ids=["v1_with_parent", "header_len", "payload_len", "parent_len", "reserved"],
)
def test_bad_parent_header_is_only_removed_on_load(tmp_path: Path, offset: int) -> None:
    path = tmp_path / "block.bin"
    store_blocks([str(path)], memoryview(PAYLOAD), [0], SIZE, parents=[b"parent"])
    data = bytearray(path.read_bytes())
    data[offset] = 1
    path.write_bytes(data)
    assert read_parent(str(path)) is None and path.exists()
    with pytest.raises(CorruptBlockError):
        load_blocks([str(path)], memoryview(bytearray(SIZE)), [0], SIZE)
    assert not path.exists()


@pytest.mark.parametrize("delta", [-1, 1], ids=["truncated", "oversized"])
def test_wrong_file_size_is_removed(block: Path, delta: int) -> None:
    os.truncate(block, block.stat().st_size + delta)
    with pytest.raises(CorruptBlockError) as error:
        load_blocks([str(block)], memoryview(bytearray(SIZE)), [0], SIZE)
    assert error.value.num_succeeded == 0
    assert not block.exists()


@pytest.mark.parametrize(
    "offset",
    [0, 4, 6, 8, 16, 20, HEADER_BYTES],
    ids=[
        "magic",
        "version",
        "header_len",
        "payload_len",
        "crc",
        "parent_len",
        "payload",
    ],
)
def test_bit_flip_is_detected_and_removed(block: Path, offset: int) -> None:
    _flip_bit(block, offset)
    with pytest.raises(CorruptBlockError):
        load_blocks([str(block)], memoryview(bytearray(SIZE)), [0], SIZE)
    assert not block.exists()


def test_corrupt_middle_block_stops_after_verified_prefix(tmp_path: Path) -> None:
    paths = [str(tmp_path / f"{i}.bin") for i in range(3)]
    offsets = [0, 1, 2]
    store_blocks(paths, memoryview(b"abc"), offsets, 1)
    _flip_bit(Path(paths[1]), -1)
    last = Path(paths[2]).read_bytes()
    data = bytearray(b"...")
    with pytest.raises(CorruptBlockError) as error:
        load_blocks(paths, memoryview(data), offsets, 1)
    assert error.value.num_succeeded == 1
    assert data[0:1] == b"a" and data[2:] == b"."
    assert not Path(paths[1]).exists()
    assert Path(paths[2]).read_bytes() == last


def test_missing_block_reports_progress_without_removal(block: Path) -> None:
    paths = [str(block), str(block.with_name("missing.bin"))]
    with patch("os.remove") as remove, pytest.raises(FileNotFoundError) as error:
        load_blocks(paths, memoryview(bytearray(2 * SIZE)), [0, SIZE], SIZE)
    assert error.value.num_succeeded == 1
    remove.assert_not_called()


def test_read_error_preserves_the_block(block: Path) -> None:
    with (
        patch("os.readv", side_effect=OSError("I/O error")),
        pytest.raises(OSError, match="I/O error"),
    ):
        load_blocks([str(block)], memoryview(bytearray(SIZE)), [0], SIZE)
    assert block.exists()


def test_existing_block_is_skipped(block: Path) -> None:
    original = block.read_bytes()
    store_blocks([str(block)], memoryview(b"xxxx"), [0], SIZE)
    assert block.read_bytes() == original


def test_concurrent_publish_keeps_the_winner_and_cleans_up(tmp_path: Path) -> None:
    def publish_first(src, dst):
        os.link(src, dst)
        raise FileExistsError

    path = tmp_path / "block.bin"
    with patch("os.replace", publish_first):
        store_blocks([str(path)], memoryview(PAYLOAD), [0], SIZE)
    assert list(tmp_path.iterdir()) == [path]


def test_short_writes_resume_in_header_and_payload(tmp_path: Path) -> None:
    def short_write(fd, buffers):
        return os.write(fd, b"".join(buffers)[:17])

    paths = [str(tmp_path / "block.bin")]
    with patch("os.writev", short_write):
        store_blocks(paths, memoryview(PAYLOAD), [0], SIZE, parents=[bytes(32)])
    data = bytearray(SIZE)
    load_blocks(paths, memoryview(data), [0], SIZE)
    assert data == PAYLOAD


def test_failed_write_leaves_no_file(tmp_path: Path) -> None:
    with (
        patch("os.writev", side_effect=OSError("disk full")),
        pytest.raises(OSError, match="disk full"),
    ):
        store_blocks([str(tmp_path / "block.bin")], memoryview(PAYLOAD), [0], SIZE)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("transfer", [load_blocks, store_blocks])
@pytest.mark.parametrize("offset", [-1, 1])
def test_invalid_offsets_rejected_before_io(tmp_path: Path, transfer, offset) -> None:
    paths = [str(tmp_path / name) for name in ("first", "second")]
    with pytest.raises(ValueError, match="out of bounds"):
        transfer(paths, memoryview(bytearray(SIZE)), [0, offset], SIZE)
    assert not list(tmp_path.iterdir())
