/*

 */
#ifndef _BSE_HPP_
#define _BSE_HPP_


#include "environment.hpp"
#include "numvec_impl.hpp"
#include "numtns_impl.hpp"
#include "domain.hpp"
#include "fourier.hpp"
#include "spinor.hpp"
#include "hamiltonian.hpp"
#include "utility.hpp"
#include "lapack.hpp"
#include "esdf.hpp"
#include <cmath>
#include <limits>

#ifdef ELSI
//extern "C" {
#include  <elsi.h>
//}
#endif
#ifdef ELPA
#include  <elpa/elpa.h>
#endif


namespace dgdft
{
  class BSE
  {
  private:
    Int nv_oper_;  // Number of valence bands for constructing operators
    Int nc_oper_;  // Number of conduction bands for constructing operators
    Int n_oper_;   // Number of energy bands for constructing operators
    Int nv_ener_;  // Calculate the number of valence bands of energy
    Int nc_ener_;  // Calculate the number of conduction bands of energy
    Int n_ener_;   //  Calculate the number of energy bands
    Int ntot_;     // real space Corase grid
    Int ntotFine_; // real space rho grid
    Int nv_;
    Int vcrank_ratio_;
    Int vsrank_ratio_;
    Int ssrank_ratio_;
    Int nstate_;

    Int nspin_;         // spinor
    DblNumMat density_; // rho
    DblNumMat vxc_;     // exchange-correlation potential
    DblNumVec eigDFTVal_;  // energy
    DblNumVec eigGWVal_;  // energy
    DblNumVec eVxc_gw_; // exchange-correlation energy
    Real vol_;          // Vol
    Domain domain_;     // domain

  public:
    // *********************************************************************
    // Constructor and destructor
    // *********************************************************************
    void Setup(Hamiltonian &ham, Spinor &psi, Fourier &fft, const Domain &dm,DblNumVec&EigValtmp);

    void CalculateBSE(Spinor &psi, Fourier &fft, const Domain &dm);
    void BSE_KR_product(DblNumMat &psiRow, Int n0, Int n1, Int n2,Int n3,Int adddirection1,Int adddirection2,DblNumMat &psiphiRow);
    void FFTR2C(Fourier &fft, DblNumMat &psiphi, CpxNumMat &PsiPhi);
    void KR_product(DblNumMat &psiRow, Int n1, Int n2, Int nbands, Int ntotLocal, std::string KR_type,DblNumMat &psiphiRow);
    void inverse(CpxNumMat &epsilonblock);
    template <typename F> void printCpx(F &Mat, std::ostream &out);
    template <typename F> void printCpxM(F &Mat, std::ostream &out);
    void CalculateCoulomb(Fourier &fft, DblNumVec &Vcoul, Real &Vcoul0);
static    void ComputeDistributedMMT(const CpxNumMat& M_local, CpxNumMat& C_out, int ntot_global, MPI_Comm comm, Real &timeMPItotal, Real &timeGemmtotal,Real &timeLacpytotal,const int BLOCK_SIZE = 64);
static   void ATBCGEMM(const CpxNumMat &PsiPhiRowCC, const CpxNumMat &epsilonblock, const CpxNumMat &PsiPhiColVV,DblNumMat &HccvvLocal, MPI_Comm comm,Real &timeMPItotal,Real &timeGemmtotal,Real &timeLacpytotal , int blkSize = 64);
  void HCCVVTOCVCV(const DblNumMat& local_src,DblNumMat& local_dst, int Nc,int Nv,MPI_Comm comm,Real &timeMPItotal,Real &timeLacpytotal,int batch_cols = 64);
static  void getpsiMuLocal(DblNumMat &psiCol, IntNumVec &pivQR_, Int rk, DblNumMat &psiMu, const Domain &domain_);
static void getVaux(const Domain &domain, const int ntotLocal, const int n_bands_left, const int n_bands_right, const CpxNumMat &PsiLeft, const CpxNumMat &PhiRight, const DblNumVec &Vcoul, DblNumMat &HvcBlock, Real &timeMPItotal,Real &timeGemmtotal, int BLOCK_SIZE=64);

void calculate_ws_distance(DblNumMat &adot, DblNumVec &trunc_shift, Int &ncell, DblNumVec&ws_dist);

void generatewfn(DblNumMat &psiCol);
void generateeig(DblNumVec &randeig);
  };
}
#endif // _BSE_HPP_

