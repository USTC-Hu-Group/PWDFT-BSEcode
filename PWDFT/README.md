1.Software installation

1)Modify env.sh
In the Intel mkl environment, the following three math libraries libxc, fftw, and mkl paths need to be provided
export LIBXC_DIR=
export FFTW_DIR=
export MKL_ROOT=
export YAML_DIR=
If using openmpi, you need to modify make.inc [CC/CXX/FC, MKL_LIB, etc.] by yourself.

2）Execute commands sh compile.sh

2.input parameter
1) config.yaml
#Mixed parameters
Mixing_Variable:       potential
Mixing_Type:           broyden
Mixing_StepLength:     0.7
Mixing_MaxDim:         20
#Diagonalization parameters
Eig_MaxIter:           10
Eig_Tolerance:         1e-7
Eig_Min_Tolerance:     1e-9
PeriodTable:    x_HGH.bin #HGH/ONCV
UPF_File:
  -  x1_ONCV.upf  #Pseudopotential files of different elements
  -  x2_ONCV.upf
PeriodTable:    x_HGH.bin

Atom_Types_Num:        2   #Atomic species
Atom_Type:             [ 42, 16 ]  #The periodic table number of each atom

Super_Cell: [ 10.214734453116142, 11.795029995842626, 27.897585104690275 ] #Lattice parameters

Atom_Num: [ 4 , 8 ]     #Number of atoms per type

Atom_Red:
- [ 000, 000, 000 ]    # Atomic coordinates
#Diagonalization method(PPCG/LOBPCG)
PW_Solver:             LOBPCG
#Kinetic energy truncation
Ecut_Wavefunction:     40
#Exchange-Correlation Type
XC_Type:               XC_LDA_XC_TETER93
#standard GW-BSE parameters
IsGWisdf: 0
IsBSEisdf: 0
Nv_oper: 16 #The number of valence bands in GW-BSE
Nc_oper: 24 #The number of conduction bands in GW-BSE
Nv_ener: 16 #In general, Nv_ener=Nv_oper;
Nc_ener: 24 #In general, Nc_ener=Nc_oper;
Frequency_Dependence:   COHSEX
Coulomb_screen:         Semiconductor
Coulomb_Trunction: spherical_truncation
spherical_trunction_radius: 5.0
Output_Excitation_Energy: 1 #Output the GW-BSE results
