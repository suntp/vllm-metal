#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Optional research build. MLX encoder internals are version specific.
set -euo pipefail
cd "$(dirname "$0")"
python="${PYTHON:-python3}"
"$python" -c 'from importlib.metadata import version
if version("mlx") != "0.32.5":
    raise SystemExit("Tree replay requires MLX 0.32.5")'
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
nb=$("$python" -c 'import nanobind;print(nanobind.__path__[0])')
mlx=$("$python" -c 'import mlx;print(list(mlx.__path__)[0])')
inc=$("$python" -c 'import sysconfig; print(sysconfig.get_path("include"))')
flags=(-std=c++20 -Wall -fPIC -O3 -DNDEBUG -fvisibility=hidden -I"$nb/include" -I"$inc")
xcrun clang++ "${flags[@]}" -I"$nb/ext/robin_map/include" -c "$nb/src/nb_combined.cpp" -o "$build/nb.o"
xcrun clang++ "${flags[@]}" -DNB_DOMAIN=mlx -I"$mlx/include" -I"$mlx/include/metal_cpp" \
  -fno-access-control graph.mm "$build/nb.o" -bundle -undefined dynamic_lookup \
  -L"$mlx/lib" -lmlx -framework Metal -framework Foundation -Wl,-rpath,"$mlx/lib" -o "$build/_tree_ops.so"
mv "$build/_tree_ops.so" ../_tree_ops.so
