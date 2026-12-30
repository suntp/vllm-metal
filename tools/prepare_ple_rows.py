# SPDX-License-Identifier: Apache-2.0
"""Prepare a standalone Qwen4 model view with one SSD record per PLE row."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def prepare(source: Path, target: Path) -> int:
    """Leave the checkpoint untouched. Publish the model view only when complete."""
    from mlx_vlm.models.qwen4_exp.ple_storage import (
        materialize_interleaved_ple_store,
        prepare_external_ple_model,
    )

    source = source.resolve(strict=True)
    target = target.absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    # A sibling staging directory preserves relative manifest paths at rename.
    with TemporaryDirectory(dir=target.parent, prefix=".ple-") as tmp:
        view = Path(tmp)
        provenance = prepare_external_ple_model(source, view)
        manifest = view / provenance["external_ple_manifest"]
        index = materialize_interleaved_ple_store(source, manifest)
        size = index["row_stride"] * index["row_count"]
        if (view / index["data_file"]).stat().st_size != size:
            raise ValueError("Incomplete PLE row store")
        view.rename(target)
    return size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Existing quantized checkpoint")
    parser.add_argument("target", type=Path, help="New directory on the same volume")
    args = parser.parse_args()
    size = prepare(args.source, args.target)
    print(json.dumps({"model": str(args.target), "ple_bytes": size}))


if __name__ == "__main__":
    main()
