#! /bin/bash
source ./module.sh
DIST_DIR=$( cd -P -- "$(dirname -- "$0")" && pwd -P )
export DGDFT_DIR=${DIST_DIR}
#export LIBXC_DIR=/public/software/libxc/4.0.1
export LIBXC_DIR=/public/home/wuwt/lib/libxc
export FFTW_DIR=/public/home/wuwt/lib/fftw
export MKL_ROOT=/public/software/intel/oneapi/2024.1.0/mkl/2024.1
export YAML_DIR=/public/home/wuwt/lib/yaml
