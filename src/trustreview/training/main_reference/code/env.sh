#!/usr/bin/env bash
export E4_PREFIX=/opt/conda/envs/e4
export LD_LIBRARY_PATH="$E4_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$E4_PREFIX/bin:$PATH"
