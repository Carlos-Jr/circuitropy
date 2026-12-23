#!/usr/bin/env bash
# Build the Linux wheel, with both Rust binaries inside, for the architecture of
# the container it runs in. Run it in the official manylinux_2_28 image, from the
# repository root (use podman or docker; aarch64 images are named accordingly):
#
#   podman run --rm --security-opt label=disable -v "$PWD:/io" -w /io \
#     quay.io/pypa/manylinux_2_28_x86_64 scripts/build_linux_wheel.sh
#
# Usage: build_linux_wheel.sh [output directory, default: dist]
#
# The binaries are linked against glibc, not musl, because wgpu loads the Vulkan
# loader at run time.

set -euo pipefail

GLIBC_MAX=2.28

die() { echo "build_linux_wheel: $*" >&2; exit 1; }

[[ -d /opt/python ]] || die "run this inside quay.io/pypa/manylinux_2_28_<arch>, see the top of the script"

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
outdir="$(realpath -m "${1:-$repo/dist}")"
arch="$(uname -m)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

# Work on a copy: the repository may be mounted read-only, and nothing but the
# output directory should be written to it (least of all by root).
stage="$work/src"
mkdir -p "$stage"
tar -C "$repo" \
  --exclude=target --exclude=circuitropy/bin --exclude=__pycache__ \
  -cf - pyproject.toml README.md LICENSE circuitropy |
  tar -C "$stage" -xf -

export RUSTUP_HOME="$work/rustup" CARGO_HOME="$work/cargo"
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs |
  sh -s -- -y --profile minimal --no-modify-path
export PATH="$CARGO_HOME/bin:$PATH"

# The wheel must run on any CPU of this architecture: no target-cpu=native.
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS

# Fail on a binary that would not start on the oldest system the tag promises.
check_portable() {
  local binary="$1" newest library
  newest="$(readelf --version-info --wide "$binary" |
    grep -oE 'GLIBC_[0-9]+(\.[0-9]+)+' | sed 's/^GLIBC_//' | sort -uV | tail -n 1)"
  [[ -n "$newest" ]] || die "$binary: no glibc symbol versions found"
  [[ "$(printf '%s\n' "$newest" "$GLIBC_MAX" | sort -V | tail -n 1)" == "$GLIBC_MAX" ]] ||
    die "$binary needs glibc $newest, newer than $GLIBC_MAX"
  while read -r library; do
    case "$library" in
      libc.so.6 | libm.so.6 | libgcc_s.so.1 | libdl.so.2 | libpthread.so.0 | librt.so.1) ;;
      ld-linux*.so.*) ;;
      *) die "$binary links to $library" ;;
    esac
  done < <(readelf -d --wide "$binary" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p')
  echo "$(basename "$binary"): glibc $newest or newer"
}

mkdir -p "$stage/circuitropy/bin"
for crate in iron_circuit_sim:circuit_sim eo_do_rs:eo_do_rs; do
  name="${crate#*:}"
  cargo build --release --locked \
    --manifest-path "$stage/circuitropy/${crate%:*}/Cargo.toml" \
    --target-dir "$work/target/${crate%:*}"
  binary="$stage/circuitropy/bin/$name"
  install -m 755 "$work/target/${crate%:*}/release/$name" "$binary"
  strip "$binary"
  check_portable "$binary"
done

# The binaries do not link to Python, so one py3-none wheel serves every version;
# the interpreter used here is only the one that runs the build.
/opt/python/cp312-cp312/bin/python -m venv "$work/venv"
"$work/venv/bin/pip" install --quiet build
"$work/venv/bin/python" -m build --wheel --outdir "$work/dist" \
  -C--build-option=--plat-name="manylinux_2_28_$arch" "$stage"

wheels=("$work"/dist/*-py3-none-manylinux_2_28_"$arch".whl)
[[ -f "${wheels[0]}" ]] || die "no py3-none-manylinux_2_28_$arch wheel was built"
# pip restores the executable bit only if the archive carries it.
"$work/venv/bin/python" - "${wheels[0]}" <<'PY'
import sys
import zipfile

modes = {i.filename: i.external_attr >> 16 for i in zipfile.ZipFile(sys.argv[1]).infolist()}
for name in ("circuit_sim", "eo_do_rs"):
    if not modes.get(f"circuitropy/bin/{name}", 0) & 0o111:
        sys.exit(f"build_linux_wheel: {name} is missing from the wheel or not executable")
PY

mkdir -p "$outdir"
cp "${wheels[0]}" "$outdir/"
# The container runs as root: hand the result to the owner of the repository.
chown "$(stat -c %u:%g "$repo")" "$outdir" "$outdir/$(basename "${wheels[0]}")"
echo "Built $outdir/$(basename "${wheels[0]}")"
