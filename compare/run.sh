#!/bin/sh
# Times truegrad, Candle, and tch-rs on one CPU thread.
# libtorch comes from the local PyTorch install when LIBTORCH is unset.
set -eu
cd "$(dirname "$0")"
if [ -z "${LIBTORCH:-}" ]; then
  LIBTORCH="$(python3 -c 'import torch, os; print(os.path.dirname(torch.__file__))' 2>/dev/null || true)"
  if [ -n "$LIBTORCH" ]; then
    export LIBTORCH
    export LD_LIBRARY_PATH="${LIBTORCH}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
fi
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export RAYON_NUM_THREADS=1
export LIBTORCH_BYPASS_VERSION_CHECK="${LIBTORCH_BYPASS_VERSION_CHECK:-1}"
if [ "$(uname -s)" = "Linux" ]; then
  export CXX="${CXX:-g++}"
  export CC="${CC:-gcc}"
  export RUSTFLAGS="${RUSTFLAGS:--C linker=gcc}"
else
  export DYLD_LIBRARY_PATH="${LIBTORCH:+${LIBTORCH}/lib}${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
fi
# Each library is its own binary so the memory figure is not libtorch
# mapped into the truegrad run.
cargo +stable build --release --no-default-features
echo "----- truegrad -----"
./target/release/truegrad-compare truegrad
cargo +stable build --release --no-default-features --features candle
echo "----- candle -----"
./target/release/truegrad-compare candle
cargo +stable build --release --no-default-features --features tch
echo "----- tch -----"
./target/release/truegrad-compare tch
