/*

 */
#ifndef _GW_HPP_
#define _GW_HPP_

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
#include "bse.hpp"
#include <cmath>
#include <limits>

namespace dgdft
{
  class GW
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
    // Int               ntotR2C_;              //Corase grid
    //  Int               ntotC2C_;
    Int nspin_;         // spinor
    DblNumMat density_; // rho
    DblNumMat vxc_;     // exchange-correlation potential
//    DblNumVec eigVal_;  // energy
    DblNumVec eVxc_gw_; // exchange-correlation energy
    Real vol_;          // Vol
    Domain domain_;     // domain

  public:
    DblNumVec eigVal_;
    // *********************************************************************
    // Constructor and destructor
    // *********************************************************************
    void Setup(Hamiltonian &ham, Spinor &psi, Fourier &fft, const Domain &dm);

    void CalculateGW_exact(Spinor &psi, Fourier &fft, const Domain &dm);
    void FFTR2C(Fourier &fft, DblNumMat &psiphi, CpxNumMat &PsiPhi);
    void KR_product(DblNumMat &psiRow, Int n1, Int n2, Int nbands, Int ntotLocal, std::string KR_type,DblNumMat &psiphiRow);
    IntNumVec gw_getColsMapForward(int width);
    void gw_ExchangeCols(IntNumVec  colsMapForward, DblNumVec & input);
    void gw_ExchangeCols(IntNumVec  colsMapForward, DblNumMat & input);
    void inverse(CpxNumMat &epsilonblock);
    void computeIdxNum(int start,int end,int &idx,int &num_local_indexes);
    template <typename F> void printCpx(F &Mat, std::ostream &out);
    template <typename F> void printCpxM(F &Mat, std::ostream &out);

    void CalculateCoulomb(Fourier &fft, DblNumVec &Vcoul, Real &Vcoul0);
    void calculate_ws_distance(DblNumMat &adot, DblNumVec &trunc_shift, Int &ncell, DblNumVec&ws_dist);
    void generatewfn(DblNumMat &psiCol);
    void generateeig(DblNumVec &randeig);
  };
}

#endif // _GW_HPP_
