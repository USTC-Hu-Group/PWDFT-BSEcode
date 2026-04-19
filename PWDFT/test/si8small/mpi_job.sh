#!/bin/sh
#SBATCH --job-name=pwdft
#SBATCH --nodes=1 
#SBATCH --ntasks-per-node=2 
#SBATCH --cpus-per-task=1
#SBATCH --partition=normal
#SBATCH --exclusive
# load the environment

module purge      
module add mpi/2021.12 compiler/2024.1.0 compiler-rt/2024.1.0 ifort/2024.1.0 tbb/2021.12 compiler/gcc/14.1.0 oclfpga/2024.1.0 compiler/cmake-compiler/3.20.1 mkl/2024.1
module add cuda/12.4
export LD_LIBRARY_PATH=/public/home/wuwt/lib/fftw/lib:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=/public/home/wuwt/lib/elpa/lib:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=/public/software/compiler/gcc/14.1.0/lib64:$LD_LIBRARY_PATH
mpirun -np $SLURM_NTASKS /public/home/wuwt/soft/pwdft/zenodo/PWDFT/examples/pwdft
