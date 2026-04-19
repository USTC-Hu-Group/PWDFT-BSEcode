/*
/// @brief calculate BSE(TDA) in pwdft
*/
#include "bse.hpp"
#include "utility.hpp"
#include "blas.hpp"
#include "lapack.hpp"
#include "scalapack.hpp"
#include "mpi_interf.hpp"
/// #include  "nvToolsExt.h"
#define SINGLE_PRECISION_GEMM

#ifdef SINGLE_PRECISION_GEMM
#include <stdio.h>
#include <stdlib.h>
#endif

#ifdef GPU
#include "cu_numvec_impl.hpp"
#include "cu_numtns_impl.hpp"
#include "cublas.hpp"
#endif

using namespace dgdft::PseudoComponent;
using namespace dgdft::scalapack;
using namespace dgdft::esdf;

namespace dgdft
{
  void BSE::Setup(Hamiltonian &ham, Spinor &psi, Fourier &fft, const Domain &dm, DblNumVec &EigValtmp)
  {

    MPI_Barrier(domain_.comm);
    int mpirank;
    MPI_Comm_rank(domain_.comm, &mpirank);
    int mpisize;
    MPI_Comm_size(domain_.comm, &mpisize);
    vxc_ = ham.Vxc();
    nspin_ = psi.NumComponent();
    ntot_ = psi.NumGridTotal();
    Int nstate = psi.NumState();
    nstate_ = psi.NumStateTotal();
    ntotFine_ = fft.domain.NumGridTotalFine();
    nv_oper_ = esdfParam.nv_oper;
    nv_ = ham.NumOccupiedState();
    nc_oper_ = esdfParam.nc_oper;
    nv_ener_ = esdfParam.nv_ener;
    nc_ener_ = esdfParam.nc_ener;
    n_ener_ = nv_ener_ + nc_ener_;
    n_oper_ = nc_oper_ + nv_oper_;
    eigDFTVal_ = ham.EigVal();
    eigGWVal_ = EigValtmp;
    vcrank_ratio_ = esdfParam.vcrank_ratio;
    vsrank_ratio_ = esdfParam.vsrank_ratio;
    ssrank_ratio_ = esdfParam.ssrank_ratio;
    vol_ = dm.Volume();
    Real fac = 2.0;
    domain_ = dm;
  }

  void BSE::ATBCGEMM(
      const CpxNumMat &PsiPhiRowCC,  
      const CpxNumMat &epsilonblock, 
      const CpxNumMat &PsiPhiColVV,  
      DblNumMat &HccvvLocal,      
      MPI_Comm comm,
      Real &timeMPItotal, Real &timeGemmtotal, Real &timeLacpytotal,
      int blocksize)
  {
    Real timeSta, timeEnd;
    Real timeMPI = 0.0, timeGemm = 0.0, timeLacpy = 0.0;
    Real timeTotal_sta, timeTotal_end;
    Real timeAlloc = 0.0, timeSplit = 0.0, timeReal = 0.0;
    Real timeTempSta, timeTempEnd;

    GetTime(timeTotal_sta);

    int mpirank, mpisize;
    MPI_Comm_rank(comm, &mpirank);
    MPI_Comm_size(comm, &mpisize);

    int ntotLocal = PsiPhiRowCC.m();
    int KRCCbandnum = PsiPhiRowCC.n();
    int ntot_ = epsilonblock.n();
    int numKrVVPthread = PsiPhiColVV.n();
    int nb = blocksize;


    if (HccvvLocal.m() != KRCCbandnum || HccvvLocal.n() != numKrVVPthread)
      HccvvLocal.Resize(KRCCbandnum, numKrVVPthread);
    std::fill(HccvvLocal.Data(),
              HccvvLocal.Data() + (size_t)KRCCbandnum * numKrVVPthread,
              0.0);


    GetTime(timeTempSta);
    DblNumMat RowCC_Re(ntotLocal, KRCCbandnum);
    DblNumMat RowCC_Im(ntotLocal, KRCCbandnum);
#pragma omp parallel for schedule(static)
    for (int j = 0; j < KRCCbandnum; ++j)
      for (int i = 0; i < ntotLocal; ++i)
      {
        RowCC_Re(i, j) = PsiPhiRowCC(i, j).real();
        RowCC_Im(i, j) = PsiPhiRowCC(i, j).imag();
      }
    GetTime(timeTempEnd);
    timeSplit += timeTempEnd - timeTempSta;


    GetTime(timeTempSta);

    DblNumMat eps_Re(ntotLocal, nb);
    DblNumMat eps_Im(ntotLocal, nb);


    DblNumMat T_Re(KRCCbandnum, nb);
    DblNumMat T_Im(KRCCbandnum, nb);

    DblNumMat ColVV_Re(nb, numKrVVPthread);
    DblNumMat ColVV_Im(nb, numKrVVPthread);

    GetTime(timeTempEnd);
    timeAlloc += timeTempEnd - timeTempSta;


    int num_slices = (ntot_ + nb - 1) / nb;

    for (int s_idx = 0; s_idx < num_slices; ++s_idx)
    {
      int s = s_idx * nb;
      int cur_nb = std::min(nb, ntot_ - s);


      GetTime(timeTempSta);
#pragma omp parallel for schedule(static)
      for (int j = 0; j < cur_nb; ++j)
        for (int i = 0; i < ntotLocal; ++i)
        {
          eps_Re(i, j) = epsilonblock(i, s + j).real();
          eps_Im(i, j) = epsilonblock(i, s + j).imag();
        }
      GetTime(timeTempEnd);
      timeReal += timeTempEnd - timeTempSta;


      GetTime(timeSta);


      blas::Gemm('T', 'N', KRCCbandnum, cur_nb, ntotLocal,
                 1.0, RowCC_Re.Data(), ntotLocal,
                 eps_Re.Data(), ntotLocal,
                 0.0, T_Re.Data(), KRCCbandnum);
      blas::Gemm('T', 'N', KRCCbandnum, cur_nb, ntotLocal,
                 1.0, RowCC_Im.Data(), ntotLocal,
                 eps_Im.Data(), ntotLocal,
                 1.0, T_Re.Data(), KRCCbandnum);


      blas::Gemm('T', 'N', KRCCbandnum, cur_nb, ntotLocal,
                 1.0, RowCC_Re.Data(), ntotLocal,
                 eps_Im.Data(), ntotLocal,
                 0.0, T_Im.Data(), KRCCbandnum);
      blas::Gemm('T', 'N', KRCCbandnum, cur_nb, ntotLocal,
                 -1.0, RowCC_Im.Data(), ntotLocal,
                 eps_Re.Data(), ntotLocal,
                 1.0, T_Im.Data(), KRCCbandnum);

      GetTime(timeEnd);
      timeGemm += timeEnd - timeSta;

      GetTime(timeSta);
      MPI_Allreduce(MPI_IN_PLACE, T_Re.Data(),
                    KRCCbandnum * cur_nb, MPI_DOUBLE, MPI_SUM, comm);
      MPI_Allreduce(MPI_IN_PLACE, T_Im.Data(),
                    KRCCbandnum * cur_nb, MPI_DOUBLE, MPI_SUM, comm);
      GetTime(timeEnd);
      timeMPI += timeEnd - timeSta;


      GetTime(timeTempSta);
#pragma omp parallel for schedule(static)
      for (int j = 0; j < numKrVVPthread; ++j)
        for (int i = 0; i < cur_nb; ++i)
        {
          ColVV_Re(i, j) = PsiPhiColVV(s + i, j).real();
          ColVV_Im(i, j) = PsiPhiColVV(s + i, j).imag();
        }
      GetTime(timeTempEnd);
      timeReal += timeTempEnd - timeTempSta;


      GetTime(timeSta);
      blas::Gemm('N', 'N', KRCCbandnum, numKrVVPthread, cur_nb,
                 1.0, T_Re.Data(), KRCCbandnum,
                 ColVV_Re.Data(), nb,
                 1.0, HccvvLocal.Data(), KRCCbandnum);
      blas::Gemm('N', 'N', KRCCbandnum, numKrVVPthread, cur_nb,
                 -1.0, T_Im.Data(), KRCCbandnum,
                 ColVV_Im.Data(), nb,
                 1.0, HccvvLocal.Data(), KRCCbandnum);
      GetTime(timeEnd);
      timeGemm += timeEnd - timeSta;
    }

    GetTime(timeTotal_end);
    timeMPItotal += timeMPI;
    timeGemmtotal += timeGemm;
    timeLacpytotal += timeLacpy;
  }

  void BSE::FFTR2C(Fourier &fft, DblNumMat &psiphi, CpxNumMat &PsiPhi)
  {
    const Int n2 = fft.domain.numGrid[0];
    const Int n1 = fft.domain.numGrid[1];
    const Int n0 = fft.domain.numGrid[2];

    const Int n2_half = n2 / 2 + 1;
    const Int nb = psiphi.n();

    const Int n1_dst = n2;
    const Int n0_dst = n2 * n1;
    const Int n1_src = n2_half;
    const Int n0_src = n2_half * n1;

    for (Int mu = 0; mu < nb; mu++)
    {

      SetValue(fft.inputVecR2C, 0.0);
      SetValue(fft.outputVecR2C, Z_ZERO);
      blas::Copy(ntot_, psiphi.VecData(mu), 1, fft.inputVecR2C.Data(), 1);

      FFTWExecute(fft, fft.forwardPlanR2C);

      Complex *src_ptr = fft.outputVecR2C.Data();

      Complex *dst_ptr = PsiPhi.VecData(mu);

      for (Int k = 0; k < n0; ++k)
      {
        for (Int j = 0; j < n1; ++j)
        {
          Int offset_src = k * n0_src + j * n1_src;
          Int offset_dst = k * n0_dst + j * n1_dst;
          blas::Copy(n2_half, src_ptr + offset_src, 1, dst_ptr + offset_dst, 1);
        }
      }

      for (Int k = 0; k < n0; ++k)
      {
        Int k_src = (k == 0) ? 0 : (n0 - k);
        for (Int j = 0; j < n1; ++j)
        {
          Int j_src = (j == 0) ? 0 : (n1 - j);

          const Complex *row_src_base = src_ptr + k_src * n0_src + j_src * n1_src;
          Complex *row_dst_base = dst_ptr + k * n0_dst + j * n1_dst;

          for (Int i_target = n2_half; i_target < n2; ++i_target)
          {
            Int i_src = n2 - i_target;
            row_dst_base[i_target] = std::conj(row_src_base[i_src]);
          }
        }
      }
    }
  }

  void BSE::KR_product(DblNumMat &psiRow, Int n1, Int n2, Int sect_nbands, Int ntotLocal, std::string KR_type, DblNumMat &psiphiRow)
  {
    Real fac = 2.0;
    Int nr1 = psiRow.m();

    if (KR_type == "vc")
    {

      Int k_start = nv_ - n1;
      Int j_start = nv_;

#ifdef _USE_OPENMP_
#pragma omp parallel for collapse(2) schedule(static)
#endif
      for (Int k = k_start; k < nv_; k++)
      {
        for (Int j = j_start; j < nv_ + n2; j++)
        {

          Real energy_diff = eigDFTVal_(j) - eigDFTVal_(k);

          Real prefactor = 2.0 / std::sqrt(fac * energy_diff);

          Int col_idx = (k - k_start) * n2 + (j - j_start);

#pragma omp simd
          for (Int i = 0; i < nr1; i++)
          {
            psiphiRow(i, col_idx) = prefactor * psiRow(i, k) * psiRow(i, j);
          }
        }
      }
    }
    else if (KR_type == "vn")
    {

#ifdef _USE_OPENMP_
#pragma omp parallel for schedule(static)
#endif
      for (Int i = nv_ - n1; i < nv_ + n2; i++)
      {
        Int target_col = i - (nv_ - n1);

#pragma omp simd
        for (Int k = 0; k < nr1; k++)
        {
          psiphiRow(k, target_col) = psiRow(k, sect_nbands) * psiRow(k, i);
        }
      }
    }
    else
    {
      ErrorHandling("Error: please check the type of KR_type");
    }
  }

  void BSE::BSE_KR_product(DblNumMat &psiRow, Int n0, Int n1, Int n2, Int n3, Int adddirection1, Int adddirection2, DblNumMat &psiphiRow)
  {
    Int nr1 = psiRow.m();
    if (adddirection1 == 1 && adddirection2 == 1)
    {
      Int len_k = n1 - n0;
      Int len_j = n3 - n2;

#ifdef _USE_OPENMP_

#pragma omp parallel for collapse(2) schedule(static)
#endif
      for (Int kk = 0; kk < len_k; kk++)
      {
        for (Int jj = 0; jj < len_j; jj++)
        {

          Int k = n0 + kk;
          Int j = n2 + jj;

          Int out_col = kk * len_j + jj;

          const double *__restrict__ ptr_k = &psiRow(0, k);
          const double *__restrict__ ptr_j = &psiRow(0, j);
          double *__restrict__ ptr_out = &psiphiRow(0, out_col);

#pragma omp simd
          for (Int i = 0; i < nr1; i++)
          {
            ptr_out[i] = ptr_k[i] * ptr_j[i];
          }
        }
      }
    }

    else if (adddirection1 == 1 && adddirection2 == 0)
    {
      Int len_k = n1 - n0;
      Int len_j = n3 - n2 + 1; 

#ifdef _USE_OPENMP_
#pragma omp parallel for collapse(2) schedule(static)
#endif
      for (Int kk = 0; kk < len_k; kk++)
      {
        for (Int jj = 0; jj < len_j; jj++)
        {
          Int k = n0 + kk;
          Int j = n3 - jj; 

          Int out_col = kk * len_j + jj; 

          const double *__restrict__ ptr_k = &psiRow(0, k);
          const double *__restrict__ ptr_j = &psiRow(0, j);
          double *__restrict__ ptr_out = &psiphiRow(0, out_col);

#pragma omp simd
          for (Int i = 0; i < nr1; i++)
          {
            ptr_out[i] = ptr_k[i] * ptr_j[i];
          }
        }
      }
    }
    // 3. Case: k decreasing, j increasing
    else if (adddirection1 == 0 && adddirection2 == 1)
    {
      Int len_k = n1 - n0 + 1; 
      Int len_j = n3 - n2;

#ifdef _USE_OPENMP_
#pragma omp parallel for collapse(2) schedule(static)
#endif
      for (Int kk = 0; kk < len_k; kk++)
      {
        for (Int jj = 0; jj < len_j; jj++)
        {
          Int k = n1 - kk; 
          Int j = n2 + jj;

          Int out_col = kk * len_j + jj; 

          const double *__restrict__ ptr_k = &psiRow(0, k);
          const double *__restrict__ ptr_j = &psiRow(0, j);
          double *__restrict__ ptr_out = &psiphiRow(0, out_col);

#pragma omp simd
          for (Int i = 0; i < nr1; i++)
          {
            ptr_out[i] = ptr_k[i] * ptr_j[i];
          }
        }
      }
    }
    // 4. Case: k decreasing, j decreasing
    else if (adddirection1 == 0 && adddirection2 == 0)
    {
      Int len_k = n1 - n0 + 1;
      Int len_j = n3 - n2 + 1;

#ifdef _USE_OPENMP_
#pragma omp parallel for collapse(2) schedule(static)
#endif
      for (Int kk = 0; kk < len_k; kk++)
      {
        for (Int jj = 0; jj < len_j; jj++)
        {
          Int k = n1 - kk; 
          Int j = n3 - jj; 

          Int out_col = kk * len_j + jj;

          const double *__restrict__ ptr_k = &psiRow(0, k);
          const double *__restrict__ ptr_j = &psiRow(0, j);
          double *__restrict__ ptr_out = &psiphiRow(0, out_col);

#pragma omp simd
          for (Int i = 0; i < nr1; i++)
          {
            ptr_out[i] = ptr_k[i] * ptr_j[i];
          }
        }
      }
    }
  }

  
  void BSE::calculate_ws_distance(DblNumMat &adot, DblNumVec &trunc_shift, Int &ncell, DblNumVec &ws_dist)

  {
    Int N3 = domain_.numGridFine[2];
    Int N2 = domain_.numGridFine[1];
    Int N1 = domain_.numGridFine[0];
    Int ntotFine = N1 * N2 * N3;
    if (ws_dist.m() != ntotFine)
    {
      ws_dist.Resize(ntotFine);
    }
    double *out_ptr = ws_dist.Data();
    std::vector<std::vector<double>> shift_offsets;
    shift_offsets.reserve(pow(2 * ncell, 3));
    for (int l3 = -ncell + 1; l3 <= ncell; ++l3)
    {
      for (int l2 = -ncell + 1; l2 <= ncell; ++l2)
      {
        for (int l1 = -ncell + 1; l1 <= ncell; ++l1)
        {
          shift_offsets.push_back({(double)l1 * N1,
                                   (double)l2 * N2,
                                   (double)l3 * N3});
        }
      }
    }

    for (int k = 0; k < N3; ++k)
    {
      for (int j = 0; j < N2; ++j)
      {
        for (int i = 0; i < N1; ++i)
        {


          double px = i + trunc_shift[0];
          double py = j + trunc_shift[1];
          double pz = k + trunc_shift[2];
          double min_dist_sq = std::numeric_limits<double>::max();

          for (const auto &offset : shift_offsets)
          {
            double dx = px - offset[0];
            double dy = py - offset[1];
            double dz = pz - offset[2];

            double d2 =
                dx * (adot(0, 0) * dx + adot(0, 1) * dy + adot(0, 2) * dz) +
                dy * (adot(1, 0) * dx + adot(1, 1) * dy + adot(1, 2) * dz) +
                dz * (adot(2, 0) * dx + adot(2, 1) * dy + adot(2, 2) * dz);
            if (d2 < min_dist_sq)
            {
              min_dist_sq = d2;
            }
          }

          Int idx = i + j * N1 + k * N1 * N2;

          out_ptr[idx] = std::sqrt(std::max(0.0, min_dist_sq));
        }
      }
    }
  }

  void BSE::CalculateCoulomb(Fourier &fft, DblNumVec &Vcoul, Real &Vcoul0)
  {
    if (esdfParam.ipTypeCoulomb_trunc == "spherical_truncation")
    {

      Real radius = esdfParam.spherical_radius;
      Real tmp;
      for (Int i = 0; i < ntot_; i++)
      {
        if (fft.gkk(i) < 1e-8)
        {
          Vcoul0 = 4.0 * PI * radius * radius;
        }
        else
        {
          tmp = fft.gkk(i) * 2;
          Vcoul(i) = 8.0 * PI / tmp * (1 - cos(sqrt(tmp) * radius));
        }
      }
    }
    else if (esdfParam.ipTypeCoulomb_trunc == "box_truncation")
    {
      Int DIM = 3;
      DblNumMat adot(DIM, DIM);
      SetValue(adot, 0.0);
      for (Int i = 0; i < DIM; i++)
      {
        adot(i, i) = domain_.length[i] * domain_.length[i] / (fft.domain.numGridFine[i] * fft.domain.numGridFine[i]);
      }
      double scale = 2.0 * std::sqrt(adot(0, 0) * adot(1, 1) * adot(2, 2));

      DblNumVec trunc_shift(DIM);
      SetValue(trunc_shift, 0.5);
      Int ncell = 3;
      Int ntotFine = fft.domain.NumGridTotalFine();
      DblNumVec ws_dist(ntotFine);
      calculate_ws_distance(adot, trunc_shift, ncell, ws_dist);
      for (Int i = 0; i < ntotFine; i++)
      {
        ws_dist(i) = scale / ws_dist(i);
      }

      SetValue(fft.inputComplexVecFine, Z_ZERO);

      CpxNumVec coulGtemp(ntotFine);
      for (Int n = 0; n < ntotFine; n++)
      {
        fft.inputComplexVecFine(n) = Complex(ws_dist(n), 0.0);
      }

      FFTWExecute(fft, fft.forwardPlanFine);
      double fac = ntotFine / vol_;
      blas::Scal(ntotFine, fac, fft.outputComplexVecFine.Data(), 1);
      blas::Copy(ntotFine, fft.outputComplexVecFine.Data(), 1, coulGtemp.Data(), 1);

      std::vector<IntNumVec> KGrid(DIM);
      std::vector<IntNumVec> g_q(DIM);
      Index3 &numGrid = fft.domain.numGrid;
      for (Int idim = 0; idim < DIM; idim++)
      {
        KGrid[idim].Resize(numGrid[idim]);
        g_q[idim].Resize(ntot_);
        for (Int i = 0; i <= numGrid[idim] / 2; i++)
        {
          KGrid[idim](i) = i;
        }
        for (Int i = numGrid[idim] / 2 + 1; i < numGrid[idim]; i++)
        {
          KGrid[idim](i) = (i - numGrid[idim]);
        }
      }

      Int Nx = numGrid[0];
      Int Ny = numGrid[1];
      Int Nz = numGrid[2];

      long long idx = 0;
      for (int k = 0; k < Nz; ++k)
      {
        int gz = KGrid[2][k]; //  Z
        for (int j = 0; j < Ny; ++j)
        {
          int gy = KGrid[1][j]; //  Y
          for (int i = 0; i < Nx; ++i)
          {
            int gx = KGrid[0][i]; //  X
            g_q[0][idx] = gx;     
            g_q[1][idx] = gy;    
            g_q[2][idx] = gz; 
            idx++;
          }
        }
      }

      DblNumVec phase_factors(DIM);
      for (int d = 0; d < DIM; ++d)
      {
        phase_factors(d) = 2.0 * PI * trunc_shift(d) / static_cast<double>(domain_.numGridFine[d]);
      }
      DblNumVec Vcoultemp(ntot_);
      Int NzFine = domain_.numGridFine[2];
      Int NyFine = domain_.numGridFine[1];
      Int NxFine = domain_.numGridFine[0];
      const int stride_y = NxFine;
      const int stride_z = NxFine * NyFine;
      for (int n = 0; n < ntot_; ++n)
      {

        int gx = g_q[0](n);
        int gy = g_q[1](n);
        int gz = g_q[2](n);

        int ix = gx % NxFine;
        if (ix < 0)
          ix += NxFine;
        int iy = gy % NyFine;
        if (iy < 0)
          iy += NyFine;
        int iz = gz % NzFine;
        if (iz < 0)
          iz += NzFine;

        long long linear_idx = static_cast<long long>(ix) +
                               static_cast<long long>(iy) * stride_y +
                               static_cast<long long>(iz) * stride_z;

        double v_real = coulGtemp(linear_idx).real();
        double v_imag = coulGtemp(linear_idx).imag();
        double phase = gx * phase_factors[0] +
                       gy * phase_factors[1] +
                       gz * phase_factors[2];
        double cos_v = std::cos(phase);
        double sin_v = std::sin(phase);

        Vcoultemp(n) = v_real * cos_v + v_imag * sin_v;
      }
      Vcoul0 = Vcoultemp(0);
      Vcoultemp(0) = 0.0;
      // statusOFS << "Vcoul0" << Vcoul0 << std::endl;
      blas::Copy(ntot_, Vcoultemp.Data(), 1, Vcoul.Data(), 1);
    }
    else if (esdfParam.ipTypeCoulomb_trunc == "slab_truncation")
    {
      ErrorHandling("Error: not supporting now");
    }
    else if (esdfParam.ipTypeCoulomb_trunc == "wire_truncation")
    {
      ErrorHandling("Error: not supporting now");
    }
    else
    {
      ErrorHandling("Error: error type of Coulomb interaction");
    }
    return;
  }

  template <typename F>
  void BSE::printCpx(F &Mat, std::ostream &out)
  {
    Int r1 = Mat.m();
    // out << "test" << std::endl;
    for (Int i = 0; i < r1; i++)
    {
      out << std::fixed << std::setprecision(20) << Mat(i) << std::endl;
    }
    out.flush();
  }

  template <typename F>
  void BSE::printCpxM(F &Mat, std::ostream &out)
  {
    Int r1 = Mat.m();
    Int r2 = Mat.n();
    out << r1 << std::endl;
    out << r2 << std::endl;
    for (int j = 0; j < r2; j++)
    {
      // out<< "j="<< j<<std::endl;
      for (Int i = 0; i < r1; i++)
      {
        out << std::fixed << std::setprecision(20) << Mat(i, j) << std::endl;
      }
    }
    out.flush();
  }


  void BSE::getVaux(const Domain &domain,
                    const int ntotLocal,
                    const int n_bands_left,
                    const int n_bands_right,
                    const CpxNumMat &PsiLeft,
                    const CpxNumMat &PhiRight,
                    const DblNumVec &Vcoul,
                    DblNumMat &HvcBlock,
                    Real &timeMPItotal, Real &timeGemmtotal,
                    const int BLOCK_SIZE)
  {
    Real timeSta, timeEnd;
    Real timeMPI = 0.0, timeGemm = 0.0;
    Real timeTotal_sta, timeTotal_end;
    Real timeAlloc = 0.0, timeScale = 0.0, timeReal = 0.0;
    Real timeTempSta, timeTempEnd;

    GetTime(timeTotal_sta);

    int mpirank, mpisize;
    MPI_Comm_rank(domain.comm, &mpirank);
    MPI_Comm_size(domain.comm, &mpisize);


    long long ntot_global = 0;
    long long ntot_local_long = ntotLocal;
    GetTime(timeSta);
    MPI_Allreduce(&ntot_local_long, &ntot_global, 1, MPI_LONG_LONG, MPI_SUM, domain.comm);
    GetTime(timeEnd);
    timeMPI += timeEnd - timeSta;

    long long my_row_offset = 0;
    {
      long long rows_base = ntot_global / mpisize;
      long long rem = ntot_global % mpisize;
      my_row_offset = (mpirank < rem)
                          ? (long long)mpirank * (rows_base + 1)
                          : rem * (rows_base + 1) + (long long)(mpirank - rem) * rows_base;
    }

    double inv_vol = 1.0 / domain.Volume();
    int nb = BLOCK_SIZE;


    GetTime(timeTempSta);
    std::vector<double> row_scales(ntotLocal);
    CpxNumMat tempvc(ntotLocal, n_bands_left);
    GetTime(timeTempEnd);
    timeAlloc += timeTempEnd - timeTempSta;

    GetTime(timeTempSta);
    const std::complex<double> *psi_ptr = PsiLeft.Data();
    std::complex<double> *temp_ptr = tempvc.Data();

#pragma omp parallel for schedule(static)
    for (int i = 0; i < ntotLocal; i++)
      row_scales[i] = Vcoul(i + my_row_offset) * inv_vol;

#pragma omp parallel for schedule(static)
    for (int j = 0; j < n_bands_left; j++)
    {
      size_t col_off = (size_t)j * ntotLocal;
#pragma omp simd
      for (int i = 0; i < ntotLocal; i++)
        temp_ptr[col_off + i] = std::conj(psi_ptr[col_off + i]) * row_scales[i];
    }
    GetTime(timeTempEnd);
    timeScale += timeTempEnd - timeTempSta;


    std::vector<int> cols_per_rank(mpisize);
    std::vector<int> col_offsets(mpisize + 1, 0);
    int band_rem = n_bands_right % mpisize;
    for (int i = 0; i < mpisize; i++)
    {
      cols_per_rank[i] = (n_bands_right / mpisize) + (i < band_rem ? 1 : 0);
      col_offsets[i + 1] = col_offsets[i] + cols_per_rank[i];
    }
    int my_ncols_right = cols_per_rank[mpirank];
    int my_col_start = col_offsets[mpirank];
    int my_col_end = col_offsets[mpirank + 1];


    GetTime(timeTempSta);
    if (HvcBlock.m() != n_bands_left || HvcBlock.n() != my_ncols_right)
      HvcBlock.Resize(n_bands_left, my_ncols_right);
    std::fill(HvcBlock.Data(),
              HvcBlock.Data() + (size_t)n_bands_left * my_ncols_right, 0.0);


    CpxNumMat cpxBuf(n_bands_left, nb);
    DblNumMat dblBuf(n_bands_left, nb); 

    GetTime(timeTempEnd);
    timeAlloc += timeTempEnd - timeTempSta;


    int num_blocks = (n_bands_right + nb - 1) / nb;

    for (int b_idx = 0; b_idx < num_blocks; ++b_idx)
    {
      int s = b_idx * nb;
      int cur_nb = std::min(nb, n_bands_right - s);


      GetTime(timeSta);
      blas::Gemm('T', 'N',
                 n_bands_left, cur_nb, ntotLocal,
                 1.0,
                 tempvc.Data(), ntotLocal,
                 PhiRight.Data() + (size_t)s * ntotLocal, ntotLocal,
                 0.0,
                 cpxBuf.Data(), n_bands_left);
      GetTime(timeEnd);
      timeGemm += timeEnd - timeSta;


      GetTime(timeTempSta);
      {
        const std::complex<double> *src = cpxBuf.Data();
        double *dst = dblBuf.Data();
        size_t total = (size_t)n_bands_left * cur_nb;
#pragma omp parallel for simd schedule(static)
        for (size_t i = 0; i < total; ++i)
          dst[i] = src[i].real();
      }
      GetTime(timeTempEnd);
      timeReal += timeTempEnd - timeTempSta;

      GetTime(timeSta);
      MPI_Allreduce(MPI_IN_PLACE, dblBuf.Data(),
                    n_bands_left * cur_nb, MPI_DOUBLE, MPI_SUM,
                    domain.comm);
      GetTime(timeEnd);
      timeMPI += timeEnd - timeSta;

      int ov_start = std::max(s, my_col_start);
      int ov_end = std::min(s + cur_nb, my_col_end);

      if (ov_start < ov_end)
      {
        int ncopy = ov_end - ov_start;
        int src_col = ov_start - s;
        int dst_col = ov_start - my_col_start;

        lapack::Lacpy('A', n_bands_left, ncopy,
                      dblBuf.Data() + (size_t)src_col * n_bands_left,
                      n_bands_left,
                      HvcBlock.Data() + (size_t)dst_col * n_bands_left,
                      n_bands_left);
      }
    }


    GetTime(timeTotal_end);
    timeMPItotal = timeMPI;
    timeGemmtotal = timeGemm;
  }

  



  void BSE::ComputeDistributedMMT(const CpxNumMat &M_local,
                                  CpxNumMat &C_out,
                                  int ntot_global,
                                  MPI_Comm comm,
                                  Real &timeMPItotal, Real &timeGemmtotal, Real &timeLacpytotal,
                                  const int BLOCK_SIZE)
  {
    int mpirank, mpisize;
    MPI_Comm_rank(comm, &mpirank);
    MPI_Comm_size(comm, &mpisize);

    Real timeTotal_sta, timeTotal_end;
    Real timeStaMPI, timeEndMPI;
    Real timeStaGemm, timeEndGemm;
    Real timeStaLacpy, timeEndLacpy;
    Real timeStaAlloc, timeEndAlloc;
    Real timeMPI = 0.0, timeGemm = 0.0, timeLacpy = 0.0, timeAlloc = 0.0;

    GetTime(timeTotal_sta);

    int ntotLocal = M_local.m();
    int nvcbands = M_local.n();

    std::vector<int> rank_nrows(mpisize);
    GetTime(timeStaMPI);
    MPI_Allgather(&ntotLocal, 1, MPI_INT, rank_nrows.data(), 1, MPI_INT, comm);
    GetTime(timeEndMPI);
    timeMPI = timeMPI + timeEndMPI - timeStaMPI;

    std::vector<int> rank_col_disp(mpisize);
    int current_col = 0;
    int max_nrows = 0;
    for (int i = 0; i < mpisize; i++)
    {
      rank_col_disp[i] = current_col;
      current_col += rank_nrows[i];
      if (rank_nrows[i] > max_nrows)
        max_nrows = rank_nrows[i];
    }


    GetTime(timeStaAlloc);

    CpxNumMat buffers[2];
    buffers[0].Resize(BLOCK_SIZE, nvcbands);
    buffers[1].Resize(BLOCK_SIZE, nvcbands);

    if (C_out.m() != ntotLocal || C_out.n() != ntot_global)
    {
      C_out.Resize(ntotLocal, ntot_global);
    }
    SetValue(C_out, Z_ZERO);

    GetTime(timeEndAlloc);
    timeAlloc = timeEndAlloc - timeStaAlloc;


    int left_neighbor = (mpirank - 1 + mpisize) % mpisize;
    int right_neighbor = (mpirank + 1) % mpisize;

    MPI_Request requests[2];


    for (int chunk_start = 0; chunk_start < max_nrows; chunk_start += BLOCK_SIZE)
    {

      int my_valid_rows = 0;
      if (ntotLocal > chunk_start)
      {
        my_valid_rows = std::min(BLOCK_SIZE, ntotLocal - chunk_start);
      }


      SetValue(buffers[0], Z_ZERO);
      if (my_valid_rows > 0)
      {
        GetTime(timeStaLacpy);
        lapack::Lacpy('A', my_valid_rows, nvcbands,
                      M_local.Data() + chunk_start, ntotLocal,
                      buffers[0].Data(), BLOCK_SIZE);
        GetTime(timeEndLacpy);
        timeLacpy = timeLacpy + timeEndLacpy - timeStaLacpy;
      }


      int data_owner_rank = mpirank;

      for (int step = 0; step < mpisize; step++)
      {
        int curr_buf_idx = step % 2;
        int next_buf_idx = (step + 1) % 2;
        int owner_total_rows = rank_nrows[data_owner_rank];
        int curr_valid_rows = 0;
        if (owner_total_rows > chunk_start)
        {
          curr_valid_rows = std::min(BLOCK_SIZE, owner_total_rows - chunk_start);
        }
        int next_owner_rank = (data_owner_rank - 1 + mpisize) % mpisize;
        int next_owner_total = rank_nrows[next_owner_rank];
        int next_recv_rows = 0;
        if (next_owner_total > chunk_start)
        {
          next_recv_rows = std::min(BLOCK_SIZE, next_owner_total - chunk_start);
        }

 
        if (step < mpisize - 1)
        {
          SetValue(buffers[next_buf_idx], Z_ZERO);

          MPI_Irecv(buffers[next_buf_idx].Data(),
                    BLOCK_SIZE * nvcbands,
                    MPI_C_DOUBLE_COMPLEX,
                    left_neighbor, 0, comm, &requests[0]);

          MPI_Isend(buffers[curr_buf_idx].Data(),
                    BLOCK_SIZE * nvcbands,
                    MPI_C_DOUBLE_COMPLEX,
                    right_neighbor, 0, comm, &requests[1]);
        }


        if (curr_valid_rows > 0)
        {
          long long global_col_idx = (long long)rank_col_disp[data_owner_rank] + chunk_start;
          long long c_offset = global_col_idx * ntotLocal;
          GetTime(timeStaGemm);
          blas::Gemm('N', 'C',
                     ntotLocal, curr_valid_rows, nvcbands,
                     Z_ONE,
                     M_local.Data(), ntotLocal,
                     buffers[curr_buf_idx].Data(), BLOCK_SIZE,
                     Z_ONE,
                     C_out.Data() + c_offset, ntotLocal);
          GetTime(timeEndGemm);
          timeGemm = timeGemm + timeEndGemm - timeStaGemm;
        }

        if (step < mpisize - 1)
        {
          GetTime(timeStaMPI);
          MPI_Waitall(2, requests, MPI_STATUSES_IGNORE);
          GetTime(timeEndMPI);
          timeMPI = timeMPI + timeEndMPI - timeStaMPI;
          data_owner_rank = next_owner_rank;
        }
      }
    }

    timeMPItotal = timeMPI;
    timeGemmtotal = timeGemm;
    timeLacpytotal = timeLacpy;
    buffers[0].FreeData();
    buffers[1].FreeData();

    GetTime(timeTotal_end);
  }

  void BSE::inverse(CpxNumMat &epsilonblock)
  {
    int mpisize;
    MPI_Comm_size(domain_.comm, &mpisize);
    Int m = epsilonblock.m();
    Int n = epsilonblock.n();
    Int matrixdim = std::max(m, n);
    Int I_ONE = 1, I_ZERO = 0;
    Int contxt1, contxt2;
    Int desc_NgNg1DRow[9];
    Int desc_NgNg2D[9];
    Int nprow1, npcol1, myrow1, mycol1, info1;
    Int nprow2, npcol2, myrow2, mycol2, info2;

    // Int ncolsNgNe2D, nrowsNgNe2D, lldNgNe2D;
    Int nrowsNgNg1D, ncolsNgNg1D, lldNgNg1D;
    Int nrowsNgNg2D, ncolsNgNg2D, lldNgNg2D;

    nprow1 = mpisize;
    npcol1 = 1;
    Cblacs_get(0, 0, &contxt1);
    Cblacs_gridinit(&contxt1, "C", nprow1, npcol1);
    Cblacs_gridinfo(contxt1, &nprow1, &npcol1, &myrow1, &mycol1);

    Int BlockSizeScaLAPACK = 32;
    Int n1 = matrixdim / mpisize;
    if (contxt1 >= 0)
    {
      nrowsNgNg1D = SCALAPACK(numroc)(&matrixdim, &n1, &myrow1, &I_ZERO, &nprow1);
      ncolsNgNg1D = SCALAPACK(numroc)(&matrixdim, &matrixdim, &mycol1, &I_ZERO, &npcol1);
      lldNgNg1D = std::max(nrowsNgNg1D, 1);
    }

    SCALAPACK(descinit)
    (desc_NgNg1DRow, &matrixdim, &matrixdim, &n1, &matrixdim, &I_ZERO,
     &I_ZERO, &contxt1, &lldNgNg1D, &info1);

    if (info1 < 0)
    {
      std::ostringstream msg;
      msg << "descinit1: logic error. Info = " << info1 << std::endl;
      ErrorHandling(msg.str().c_str());
    }
    else if (info1 > 0)
    {
      std::ostringstream msg;
      msg << "descinit1: runtime error. Info = " << info1 << std::endl;
      ErrorHandling(msg.str().c_str());
    }

    Int numProcScaLAPACK = mpisize;
    Cblacs_get(0, 0, &contxt2);

    for (Int i = IRound(sqrt(double(numProcScaLAPACK))); i <= numProcScaLAPACK; i++)
    {
      nprow2 = i;
      npcol2 = numProcScaLAPACK / nprow2;
      if ((nprow2 >= npcol2) && (nprow2 * npcol2 == numProcScaLAPACK))
        break;
    }

    IntNumVec pmap2(numProcScaLAPACK);
    for (Int i = 0; i < numProcScaLAPACK; i++)
    {
      pmap2[i] = i;
    }
    Cblacs_gridmap(&contxt2, &pmap2[0], nprow2, nprow2, npcol2);
    Int mb2 = BlockSizeScaLAPACK;
    Int nb2 = BlockSizeScaLAPACK;

    if (contxt2 >= 0)
    {
      Cblacs_gridinfo(contxt2, &nprow2, &npcol2, &myrow2, &mycol2);
      nrowsNgNg2D = SCALAPACK(numroc)(&matrixdim, &mb2, &myrow2, &I_ZERO, &nprow2);
      ncolsNgNg2D = SCALAPACK(numroc)(&matrixdim, &nb2, &mycol2, &I_ZERO, &npcol2);
      lldNgNg2D = std::max(nrowsNgNg2D, 1);
    }

    CpxNumMat epsilonblock2D(nrowsNgNg2D, ncolsNgNg2D);
    SetValue(epsilonblock2D, Z_ZERO);

    SCALAPACK(descinit)
    (desc_NgNg2D, &matrixdim, &matrixdim, &mb2, &nb2, &I_ZERO,
     &I_ZERO, &contxt2, &lldNgNg2D, &info2);

    if (info2 < 0)
    {
      std::ostringstream msg;
      msg << "descinit2: logic error. Info = " << info2 << std::endl;
      ErrorHandling(msg.str().c_str());
    }
    else if (info2 > 0)
    {
      std::ostringstream msg;
      msg << "descinit2: runtime error. Info = " << info2 << std::endl;
      ErrorHandling(msg.str().c_str());
    }

    IntNumVec IPIV(nrowsNgNg2D + mb2);

    Int info;
    SCALAPACK(pzgemr2d)
    (&matrixdim, &matrixdim, epsilonblock.Data(), &I_ONE, &I_ONE, desc_NgNg1DRow,
     epsilonblock2D.Data(), &I_ONE, &I_ONE, desc_NgNg2D, &contxt1);

    SCALAPACK(pzgetrf)
    (&matrixdim, &matrixdim, epsilonblock2D.Data(), &I_ONE, &I_ONE, desc_NgNg2D, IPIV.Data(), &info);
    if (info < 0)
    {
      std::ostringstream msg;
      msg << "pdgetrf: logic error. Info = " << info << std::endl;
      ErrorHandling(msg.str().c_str());
    }
    else if (info > 0)
    {
      std::ostringstream msg;
      msg << "pdgetrf: runtime error. Info = " << info << std::endl;
      ErrorHandling(msg.str().c_str());
    }

    Int liwork = -1;
    Int lwork = -1;
    std::vector<std::complex<double>> work_query(1);
    std::vector<Int> iwork_query(1);
    SCALAPACK(pzgetri)
    (&matrixdim, epsilonblock2D.Data(), &I_ONE, &I_ONE, desc_NgNg2D, IPIV.Data(), &work_query[0], &lwork, &iwork_query[0], &liwork, &info);
    if (info < 0)
    {
      std::ostringstream msg;
      msg << "pdgetri1: logic error. Info = " << info << std::endl;
      ErrorHandling(msg.str().c_str());
    }
    else if (info > 0)
    {
      std::ostringstream msg;
      msg << "pdgetri1: runtime error. Info = " << info << std::endl;
      ErrorHandling(msg.str().c_str());
    }

    lwork = static_cast<Int>(work_query[0].real());
    liwork = iwork_query[0];
    CpxNumVec work(lwork);
    IntNumVec iwork1(liwork);
    SCALAPACK(pzgetri)
    (&matrixdim, epsilonblock2D.Data(), &I_ONE, &I_ONE, desc_NgNg2D, IPIV.Data(), work.Data(), &lwork, iwork1.Data(), &liwork, &info);
    if (info < 0)
    {
      std::ostringstream msg;
      msg << "pdgetri2: logic error. Info = " << info << std::endl;
      ErrorHandling(msg.str().c_str());
    }
    else if (info > 0)
    {
      std::ostringstream msg;
      msg << "pdgetri2: runtime error. Info = " << info << std::endl;
      ErrorHandling(msg.str().c_str());
    }

    SCALAPACK(pzgemr2d)
    (&matrixdim, &matrixdim, epsilonblock2D.Data(), &I_ONE, &I_ONE, desc_NgNg2D,
     epsilonblock.Data(), &I_ONE, &I_ONE, desc_NgNg1DRow, &contxt2);
    if (contxt1 >= 0)
    {
      Cblacs_gridexit(contxt1);
    }
    if (contxt2 >= 0)
    {
      Cblacs_gridexit(contxt2);
    }
  }


  void BSE::HCCVVTOCVCV(
      const DblNumMat &local_src,
      DblNumMat &local_dst,
      int Nc,
      int Nv,
      MPI_Comm comm, Real &timeMPItotal, Real &timeLacpytotal,
      int batch_cols)
  {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    Real timeSta, timeEnd;
    Real timeStaMPI, timeEndMPI;
    Real timeStaLacpy, timeEndLacpy;

    Real timeMPI = 0.0, timeLacpy = 0.0;

    const size_t Src_Rows = (size_t)Nc * Nc;
    const size_t Src_Cols = (size_t)Nv * Nv;
    const size_t Dst_Rows = (size_t)Nc * Nv;
    const size_t Dst_Cols = (size_t)Nc * Nv;

    const double *src_ptr = local_src.VecData(0);


    std::vector<int> my_src_global_cols;
    my_src_global_cols.reserve(Src_Cols / size + 1);
    for (int k = 0; k < Src_Cols; ++k)
    {
      if (k % size == rank)
        my_src_global_cols.push_back(k);
    }
    int my_total_src_cols = my_src_global_cols.size();


    int rows_base = Dst_Rows / size;
    int rows_rem = Dst_Rows % size;

    auto get_row_range = [&](int rk) -> std::pair<int, int>
    {
      int start = rk * rows_base + std::min(rk, rows_rem);
      int end = start + rows_base + (rk < rows_rem ? 1 : 0);
      return {start, end};
    };

    auto my_range = get_row_range(rank);
    int my_dst_row_start = my_range.first;
    int my_dst_row_count = my_range.second - my_range.first;

    auto get_target_rank = [&](int global_r_dst) -> int
    {
      int split = rows_rem * (rows_base + 1);
      if (global_r_dst < split)
        return global_r_dst / (rows_base + 1);
      else
        return rows_rem + (global_r_dst - split) / rows_base;
    };


    std::vector<std::vector<int>> map_target_rank(Nv, std::vector<int>(Nc));
    std::vector<std::vector<int>> map_local_row(Nv, std::vector<int>(Nc, -1));

    for (int v = 0; v < Nv; ++v)
    {
      for (int c = 0; c < Nc; ++c)
      {
        int global_r_dst = v * Nc + c;
        int target = get_target_rank(global_r_dst);
        map_target_rank[v][c] = target;

        if (target == rank)
        {
          map_local_row[v][c] = global_r_dst - my_dst_row_start;
        }
      }
    }

    local_dst.Resize(my_dst_row_count, Dst_Cols);

    double *dst_ptr = local_dst.VecData(0);

    size_t dst_total_elements = (size_t)my_dst_row_count * Dst_Cols;

    std::fill(dst_ptr, dst_ptr + dst_total_elements, 0.0);

    int max_local_cols;
    GetTime(timeStaMPI);
    MPI_Allreduce(&my_total_src_cols, &max_local_cols, 1, MPI_INT, MPI_MAX, comm);
    GetTime(timeEndMPI);
    timeMPI = timeMPI + timeEndMPI - timeStaMPI;
    int num_batches = (max_local_cols + batch_cols - 1) / batch_cols;

    std::vector<std::vector<std::vector<double>>> d_send_buckets(2, std::vector<std::vector<double>>(size));
    size_t est_items_per_rank = (batch_cols * Src_Rows) / size * 2;
    for (int b = 0; b < 2; ++b)
    {
      for (int i = 0; i < size; ++i)
        d_send_buckets[b][i].reserve(est_items_per_rank);
    }

    DblNumVec d_flat_send[2];
    DblNumVec d_recv_buf[2];

    IntNumVec d_scounts[2];
    IntNumVec d_rcounts[2];
    IntNumVec d_sdispls[2];
    IntNumVec d_rdispls[2];

    for (int k = 0; k < 2; ++k)
    {
      d_scounts[k].Resize(size);
      d_rcounts[k].Resize(size);
      d_sdispls[k].Resize(size);
      d_rdispls[k].Resize(size);
    }

    std::vector<MPI_Request> reqs(2, MPI_REQUEST_NULL);

    for (int b = 0; b < num_batches + 1; ++b)
    {
      int curr = b % 2;
      int prev = (b - 1) % 2;

      if (b >= 2)
      {
        GetTime(timeStaMPI);
        MPI_Wait(&reqs[curr], MPI_STATUS_IGNORE);
        GetTime(timeEndMPI);
        timeMPI = timeMPI + timeEndMPI - timeStaMPI;
      }

      if (b < num_batches)
      {
        auto &buckets = d_send_buckets[curr];
        for (auto &v : buckets)
          v.clear();

        int col_start = b * batch_cols;
        int col_end = std::min(col_start + batch_cols, my_total_src_cols);

        for (int i = col_start; i < col_end; ++i)
        {
          int k = my_src_global_cols[i];
          int v = k % Nv;

          const double *col_ptr = src_ptr + (size_t)i * Src_Rows;

          for (int r = 0; r < (int)Src_Rows; ++r)
          {
            int c = r % Nc;
            int target = map_target_rank[v][c];
            buckets[target].push_back(col_ptr[r]);
          }
        }

        for (int i = 0; i < size; ++i)
        {
          d_scounts[curr](i) = (int)buckets[i].size();
        }

        GetTime(timeStaMPI);
        MPI_Alltoall(d_scounts[curr].Data(), 1, MPI_INT,
                     d_rcounts[curr].Data(), 1, MPI_INT, comm);
        GetTime(timeEndMPI);
        timeMPI = timeMPI + timeEndMPI - timeStaMPI;

        int total_s = 0, total_r = 0;
        for (int i = 0; i < size; ++i)
        {
          d_sdispls[curr](i) = total_s;
          total_s += d_scounts[curr](i);
          d_rdispls[curr](i) = total_r;
          total_r += d_rcounts[curr](i);
        }

        d_flat_send[curr].Resize(total_s);
        d_recv_buf[curr].Resize(total_r);

        double *send_buf_ptr = d_flat_send[curr].Data();

        for (int i = 0; i < size; ++i)
        {
          int count = d_scounts[curr](i);
          if (count > 0)
          {
            int disp = d_sdispls[curr](i);
            GetTime(timeStaLacpy);
            std::memcpy(send_buf_ptr + disp,
                        buckets[i].data(),
                        count * sizeof(double));
            GetTime(timeEndLacpy);
            timeLacpy = timeLacpy + timeEndLacpy - timeStaLacpy;
          }
        }
      }

      if (b < num_batches)
      {

        MPI_Ialltoallv(d_flat_send[curr].Data(), d_scounts[curr].Data(), d_sdispls[curr].Data(), MPI_DOUBLE,
                       d_recv_buf[curr].Data(), d_rcounts[curr].Data(), d_rdispls[curr].Data(), MPI_DOUBLE,
                       comm, &reqs[curr]);
      }

      if (b > 0)
      {
        GetTime(timeStaMPI);
        MPI_Wait(&reqs[prev], MPI_STATUS_IGNORE);
        GetTime(timeEndMPI);
        timeMPI = timeMPI + timeEndMPI - timeStaMPI;

        int prev_batch_idx = b - 1;

        const double *recv_base = d_recv_buf[prev].Data();

        for (int s = 0; s < size; ++s)
        {
          int count = d_rcounts[prev](s);
          if (count == 0)
            continue;

          int s_total_cols = (Src_Cols / size) + (s < (int)(Src_Cols % size) ? 1 : 0);
          int s_batch_start = prev_batch_idx * batch_cols;
          int s_batch_end = std::min(s_batch_start + batch_cols, s_total_cols);

          int disp = d_rdispls[prev](s);
          const double *ptr = recv_base + disp;

          for (int i = s_batch_start; i < s_batch_end; ++i)
          {
            int k = s + i * size;
            int v = k % Nv;
            int v_prime = k / Nv;

            for (int r = 0; r < (int)Src_Rows; ++r)
            {
              int c = r % Nc;

              if (map_target_rank[v][c] == rank)
              {

                double val = *ptr++;
                int local_r = map_local_row[v][c];
                int c_prime = r / Nc;
                int global_c_dst = v_prime * Nc + c_prime;
                size_t dst_idx = (size_t)global_c_dst * my_dst_row_count + local_r;
                dst_ptr[dst_idx] = val;
              }
            }
          }
        }
      }
    }

    if (num_batches > 0)
    {
      GetTime(timeStaMPI);
      MPI_Wait(&reqs[(num_batches - 1) % 2], MPI_STATUS_IGNORE);
      GetTime(timeEndMPI);
      timeMPI = timeMPI + timeEndMPI - timeStaMPI;
    }
    timeMPItotal = timeMPI;
    timeLacpytotal = timeLacpy;
  }

  void BSE::CalculateBSE(Spinor &psi, Fourier &fft, const Domain &dm)
  {

    Real timeSta;
    Real timeEnd;
    Real timeSta1;
    Real timeEnd1;
    Real timeSta2;
    Real timeEnd2;

    Real timeFFT = 0.0;
    Real timeGemm = 0.0;
    Real timeSyevd = 0.0;
    Real timeinverse = 0.0;
    Real timeMPI = 0.0;
    //  Real timesort = 0.0;
    Real timeKR = 0.0;
    Real time_KR = 0.0;
    Real timeLacpy = 0.0;
    Real time_FFT = 0.0;
    Real timeStaAlltoall, timeEndAlltoall;
    Real timeStaFFT, timeEndFFT;
    Real timeStaMPI, timeEndMPI;
    Real timeStaH, timeEndH;
    Real timeStaKR, timeEndKR;
    Real timeStaSyevd, timeEndSyevd;
    Real time_Alltoall = 0;

    Real eps_ecut = esdfParam.epsilon_cutoff;
    Real ry2ev = 13.60569253;
    std::string KR_type;
    std::string Freq_Dep;
    Freq_Dep = esdfParam.ipTypeFrequency_Dep;
    MPI_Barrier(domain_.comm);
    int mpirank;
    MPI_Comm_rank(domain_.comm, &mpirank);
    int mpisize;
    MPI_Comm_size(domain_.comm, &mpisize);
    GetTime(timeStaH);

    Int numStateNvc = n_oper_ / mpisize;
    Int ntotLocal = ntot_ / mpisize;
    if (mpirank < (n_oper_ % mpisize))
    {
      numStateNvc++;
    }
    if (mpirank < (ntot_ % mpisize))
    {
      ntotLocal++;
    }
    CpxNumMat epsilonblock;
    DblNumMat psiCol(ntot_, numStateNvc, false, psi.Wavefun().Data());

    if (!esdfParam.isGW)
    {
      blas::Scal(ntot_ * numStateNvc, sqrt(double(ntot_) / vol_), psi.Wavefun().Data(), 1);
    }

    DblNumMat psiRow(ntotLocal, n_oper_);
    SetValue(psiRow, 0.0);
    GetTime(timeStaMPI);

    AlltoallForward(psiCol, psiRow, domain_.comm);

    psi.Wavefun().Reset();
    GetTime(timeEndMPI);
    // printCpxM(psiRow, psiOFS);

    timeMPI = timeMPI + timeEndMPI - timeStaMPI;
    // statusOFS << "Time for AlltoallForward         = " << timeEnd - timeSta << " [s]" << std::endl;

    DblNumVec Vcoul(ntot_); // Coulomb interaction
    SetValue(Vcoul, 0.0);

    Int nvcbands = nv_oper_ * nc_oper_;

    {
      GetTime(timeSta);
      Real Vcoul0 = 0.0;
      CalculateCoulomb(fft, Vcoul, Vcoul0);
      //  statusOFS<<"Vcoul0"<<Vcoul0<<std::endl;
      // printCpx(fft.gkk,psiOFS);
      GetTime(timeEnd);
      statusOFS << "Time for Coulomb interaction       = " << timeEnd - timeSta << "  [s]" << std::endl;
      Int numKrPthread = nvcbands / mpisize;
      if (mpirank < (nvcbands % mpisize))
      {
        numKrPthread++;
      }

      DblNumMat psiphiRow(ntotLocal, nvcbands);
      SetValue(psiphiRow, 0.0);
      DblNumMat psiphiCol(ntot_, numKrPthread);
      SetValue(psiphiCol, 0.0);

      KR_type = "vc";

      GetTime(timeSta);
      KR_product(psiRow, nv_oper_, nc_oper_, n_oper_, ntotLocal, KR_type, psiphiRow);
      GetTime(timeEnd);
      timeKR = timeKR + timeEnd - timeSta;

      statusOFS << "Time for Khatri-Rao product vc        = " << timeEnd - timeSta << "  [s]" << std::endl;

      GetTime(timeStaMPI);
      AlltoallBackward(psiphiRow, psiphiCol, domain_.comm);
      GetTime(timeEndMPI);
      psiphiRow.FreeData();
      CpxNumMat PsiPhiCol(ntot_, numKrPthread);
      SetValue(PsiPhiCol, Z_ZERO);
      timeMPI = timeMPI + timeEndMPI - timeStaMPI;
      statusOFS << "Time for AlltoallBackward         = " << timeEnd - timeSta << " [s]" << std::endl;

      GetTime(timeSta);
      FFTR2C(fft, psiphiCol, PsiPhiCol);
      GetTime(timeEnd);
      psiphiCol.FreeData();
      timeFFT = timeFFT + timeEnd - timeSta;

      CpxNumMat PsiPhiRow(ntotLocal, nv_oper_ * nc_oper_);
      SetValue(PsiPhiRow, Z_ZERO);
      statusOFS << "Time for FFTRtoC                   = " << timeEnd - timeSta << "  [s]" << std::endl;
      GetTime(timeSta);
      AlltoallForward(PsiPhiCol, PsiPhiRow, domain_.comm);
      GetTime(timeEnd);
      timeMPI = timeMPI + timeEnd - timeSta;
      statusOFS << "Time for AlltoallForward         = " << timeEnd - timeSta << " [s]" << std::endl;
      GetTime(timeSta);
      ComputeDistributedMMT(PsiPhiRow, epsilonblock, ntot_, domain_.comm, timeMPI, timeGemm, timeLacpy);
      PsiPhiRow.FreeData();
      blas::Scal(ntotLocal * ntot_, -1.0 / vol_, epsilonblock.Data(), 1);
      GetTime(timeEnd);
      statusOFS << "Time for CHI0                      = " << timeEnd - timeSta << "  [s]" << std::endl;

      GetTime(timeSta);
      long long my_row_offset = 0;
      int rows_base = ntot_ / mpisize;
      int remainder = ntot_ % mpisize;

      if (mpirank < remainder)
      {
        my_row_offset = (long long)mpirank * (rows_base + 1);
      }
      else
      {
        my_row_offset = (long long)remainder * (rows_base + 1) +
                        (long long)(mpirank - remainder) * rows_base;
      }

      std::vector<double> row_scales(ntotLocal);

#pragma omp parallel for schedule(static)
      for (int i = 0; i < ntotLocal; i++)
      {
        row_scales[i] = -Vcoul(i + my_row_offset);
      }

#ifdef _USE_OPENMP_
#pragma omp parallel for schedule(static)
#endif
      for (Int j = 0; j < ntot_; j++)
      {

        std::complex<double> *col_ptr = epsilonblock.Data() + (long long)j * ntotLocal;

#ifdef _USE_OPENMP_
#pragma omp simd
#endif
        for (Int i = 0; i < ntotLocal; i++)
        {
          col_ptr[i] *= row_scales[i];
        }
      }

#ifdef _USE_OPENMP_
#pragma omp parallel for schedule(static)
#endif
      for (Int i = 0; i < ntotLocal; i++)
      {
        long long diag_col_idx = i + my_row_offset;
        if (diag_col_idx < ntot_)
        {
          epsilonblock(i, diag_col_idx) += Z_ONE;
        }
      }

      GetTime(timeEnd);
      statusOFS << "Time for epsilon                    = " << timeEnd - timeSta << "  [s]" << std::endl;

      GetTime(timeSta);
      inverse(epsilonblock);
      GetTime(timeEnd);
      timeinverse = timeinverse + timeEnd - timeSta;
      statusOFS << "Time for inveps                    = " << timeEnd - timeSta << "  [s]" << std::endl;
      Vcoul(0) = Vcoul0;
      GetTime(timeSta);

      const double inv_vol = 1.0 / vol_;

#ifdef _USE_OPENMP_
#pragma omp parallel for schedule(static)
#endif
      for (Int j = 0; j < ntot_; j++)
      {
        double scale_factor = Vcoul(j) * inv_vol;
#pragma omp simd
        for (Int i = 0; i < ntotLocal; i++)
        {
          epsilonblock(i, j) *= scale_factor;
        }
      }

      GetTime(timeEnd);
      statusOFS << "Time for W                    = " << timeEnd - timeSta << "  [s]" << std::endl;
    }

    Int nvbse = nv_;
    Int ncbse = nc_oper_;
    Int KRVVbandnum = nvbse * nvbse;
    Int numKrVVPthread = KRVVbandnum / mpisize;
    if (mpirank < ((KRVVbandnum) % mpisize))
    {
      numKrVVPthread++;
    }
    CpxNumMat PsiPhiColVV(ntot_, numKrVVPthread);
    SetValue(PsiPhiColVV, Z_ZERO);

    {

      DblNumMat psiphiRow(ntotLocal, KRVVbandnum);
      SetValue(psiphiRow, 0.0);
      GetTime(timeSta);
      BSE_KR_product(psiRow, nv_ - nvbse, nv_ - 1, nv_ - nvbse, nv_ - 1, 0, 0, psiphiRow);
      GetTime(timeEnd);
      timeKR = timeKR + timeEnd - timeSta;
      statusOFS << "Time for BSE VV Khatri-Rao product        = " << timeEnd - timeSta << "  [s]" << std::endl;

      DblNumMat psiphiCol(ntot_, numKrVVPthread); 
      SetValue(psiphiCol, 0.0);
      GetTime(timeSta);
      AlltoallBackward(psiphiRow, psiphiCol, domain_.comm);
      GetTime(timeEnd);
      timeMPI = timeMPI + timeEnd - timeSta;
      statusOFS << "Time for AlltoallBackward         = " << timeEnd - timeSta << " [s]" << std::endl;
      psiphiRow.FreeData();
      GetTime(timeSta);
      FFTR2C(fft, psiphiCol, PsiPhiColVV);
      GetTime(timeEnd);
      psiphiCol.FreeData();
      timeFFT = timeFFT + timeEnd - timeSta;
      statusOFS << "Time for FFTRtoC                   = " << timeEnd - timeSta << "  [s]" << std::endl;
    }

    Int KRCCbandnum = ncbse * ncbse;
    CpxNumMat PsiPhiRowCC(ntotLocal, KRCCbandnum);
    SetValue(PsiPhiRowCC, Z_ZERO);
    {
      DblNumMat psiphiRow(ntotLocal, KRCCbandnum);
      SetValue(psiphiRow, 0.0);
      GetTime(timeSta);
      BSE_KR_product(psiRow, nv_, nv_ + ncbse, nv_, nv_ + ncbse, 1, 1, psiphiRow);
      GetTime(timeEnd);
      timeKR = timeKR + timeEnd - timeSta;
      statusOFS << "Time for BSE CC Khatri-Rao product        = " << timeEnd - timeSta << "  [s]" << std::endl;

      Int numKrPthread = KRCCbandnum / mpisize;
      if (mpirank < ((KRCCbandnum) % mpisize))
      {
        numKrPthread++;
      }
      DblNumMat psiphiCol(ntot_, numKrPthread); 
      SetValue(psiphiCol, 0.0);
      GetTime(timeSta);
      AlltoallBackward(psiphiRow, psiphiCol, domain_.comm);
      GetTime(timeEnd);
      timeMPI = timeMPI + timeEnd - timeSta;
      statusOFS << "Time for AlltoallBackward         = " << timeEnd - timeSta << " [s]" << std::endl;
      psiphiRow.FreeData();
      CpxNumMat PsiPhiCol(ntot_, numKrPthread); 
      SetValue(PsiPhiCol, Z_ZERO);
      GetTime(timeSta);
      FFTR2C(fft, psiphiCol, PsiPhiCol);
      GetTime(timeEnd);
      psiphiCol.FreeData();
      timeFFT = timeFFT + timeEnd - timeSta;
      statusOFS << "Time for FFTRtoC                   = " << timeEnd - timeSta << "  [s]" << std::endl;
      GetTime(timeSta);
      AlltoallForward(PsiPhiCol, PsiPhiRowCC, domain_.comm);
      GetTime(timeEnd);
      timeMPI = timeMPI + timeEnd - timeSta;
      statusOFS << "Time for AlltoallForward         = " << timeEnd - timeSta << " [s]" << std::endl;
      PsiPhiCol.FreeData();
    }

    DblNumMat HccvvLocal(KRCCbandnum, numKrVVPthread);
    SetValue(HccvvLocal, 0.0);
    GetTime(timeSta);
    ATBCGEMM(PsiPhiRowCC, epsilonblock, PsiPhiColVV, HccvvLocal, domain_.comm, timeMPI, timeGemm, timeLacpy);
    GetTime(timeEnd);
    // timeGemm = timeGemm + timeEnd - timeSta;
    statusOFS << "Time for Hccvv       = " << timeEnd - timeSta << "  [s]" << std::endl;

    PsiPhiRowCC.FreeData();
    PsiPhiColVV.FreeData();

    Int KRVCbandnum = nvbse * ncbse;
  //  timeGemm = timeGemm + timeEnd - timeSta;
    Int numKrVCPthread = KRVCbandnum / mpisize;
    if (mpirank < ((KRVCbandnum) % mpisize))
    {
      numKrVCPthread++;
    }

    DblNumMat HcvcvLocal(numKrVCPthread, KRVCbandnum); 
    SetValue(HcvcvLocal, 0.0);

    GetTime(timeSta);
    HCCVVTOCVCV(HccvvLocal, HcvcvLocal, ncbse, nvbse, domain_.comm, timeMPI, timeLacpy);
    GetTime(timeEnd);
    statusOFS << "Time for Hccvv reshape Hcvcv       = " << timeEnd - timeSta << "  [s]" << std::endl;

    HccvvLocal.FreeData();

    CpxNumMat PsiPhiRowVC(ntotLocal, KRVCbandnum); 
    SetValue(PsiPhiRowVC, Z_ZERO);
    {
      DblNumMat psiphiRow(ntotLocal, KRVCbandnum); 
      SetValue(psiphiRow, 0.0);
      GetTime(timeSta);
      BSE_KR_product(psiRow, nv_ - nvbse, nv_ - 1, nv_, nv_ + ncbse, 0, 1, psiphiRow);
      GetTime(timeEnd);
      timeKR = timeKR + timeEnd - timeSta;
      statusOFS << "Time for BSE VC Khatri-Rao product        = " << timeEnd - timeSta << "  [s]" << std::endl;
      Int numKrPthread = KRVCbandnum / mpisize;
      if (mpirank < ((KRVCbandnum) % mpisize))
      {
        numKrPthread++;
      }

      DblNumMat psiphiCol(ntot_, numKrPthread); 
      SetValue(psiphiCol, 0.0);
      GetTime(timeSta);
      AlltoallBackward(psiphiRow, psiphiCol, domain_.comm);
      GetTime(timeEnd);
      timeMPI = timeMPI + timeEnd - timeSta;
      statusOFS << "Time for AlltoallBackward         = " << timeEnd - timeSta << " [s]" << std::endl;
      psiphiRow.FreeData();
      CpxNumMat PsiPhiCol(ntot_, numKrPthread);
      SetValue(PsiPhiCol, Z_ZERO);
      GetTime(timeSta);
      FFTR2C(fft, psiphiCol, PsiPhiCol);
      GetTime(timeEnd);
      psiphiCol.FreeData();
      timeFFT = timeFFT + timeEnd - timeSta;
      statusOFS << "Time for FFTRtoC                   = " << timeEnd - timeSta << "  [s]" << std::endl;
      GetTime(timeSta);
      AlltoallForward(PsiPhiCol, PsiPhiRowVC, domain_.comm);
      GetTime(timeEnd);
      timeMPI = timeMPI + timeEnd - timeSta;
      statusOFS << "Time for AlltoallForward         = " << timeEnd - timeSta << " [s]" << std::endl;
      PsiPhiCol.FreeData();
    }
    psiRow.FreeData();

    Vcoul(0) = 0.0;

    CpxNumMat tempvc(KRVCbandnum, ntotLocal);
    SetValue(tempvc, Z_ZERO);
    Vcoul(0) = 0.0;
    GetTime(timeSta);

    DblNumMat HvcLocal(KRVCbandnum, numKrVCPthread);
    SetValue(HvcLocal, 0.0);
    //  double runTime = 0.0;
    getVaux(domain_, ntotLocal, KRVCbandnum, KRVCbandnum, PsiPhiRowVC, PsiPhiRowVC, Vcoul, HvcLocal, timeMPI, timeGemm);

    GetTime(timeEnd);

    // statusOFS << "Time for   HvcvcvGEMM       = " << runTime << " [s]" << std::endl;
    statusOFS << "Time for   Hvc       = " << timeEnd - timeSta << " [s]" << std::endl;
    tempvc.FreeData();
    PsiPhiRowVC.FreeData();

    DblNumMat HvcLocalT(numKrVCPthread, KRVCbandnum); 
    SetValue(HvcLocalT, 0.0);
    for (int i = 0; i < numKrVCPthread; i++)
      for (int j = 0; j < KRVCbandnum; j++)
      {
        HvcLocalT(i, j) = HvcLocal(j, i);
      }
    HvcLocal.FreeData();

    blas::Scal(KRVCbandnum * numKrVCPthread, 2.0, HvcLocalT.Data(), 1);
    for (int j = 0; j < KRVCbandnum; j++)
      for (int i = 0; i < numKrVCPthread; i++)
      {
        HvcLocalT(i, j) -= HcvcvLocal(i, j);
      }
    HcvcvLocal.FreeData();

    int local_rows = HvcLocalT.m();
    int local_cols = HvcLocalT.n();
    int N = ncbse * nvbse;
    int my_start = mpirank * (N / mpisize) + std::min(mpirank, N % mpisize);

    for (int r = 0; r < local_rows; ++r)
    {
      int i = my_start + r;
      if (i < local_cols)
      {
        HvcLocalT(r, i) += 2.0 * (eigGWVal_[i % ncbse + nv_] - eigGWVal_[nv_ - (i / ncbse) - 1]);
      }
    }

    GetTime(timeEndH);
    statusOFS << "Time for  Complete the construction of the Hamiltonian = " << timeEndH - timeStaH << "  [s]" << std::endl;
    if (1)
    {
      GetTime(timeStaSyevd);
      int mpisize;
      MPI_Comm_size(domain_.comm, &mpisize);
      Int m = HvcLocalT.m();
      Int n = HvcLocalT.n();
      Int matrixdim = std::max(m, n);
      Int I_ONE = 1, I_ZERO = 0;
      Int contxt1, contxt2;
      Int desc_NgNg1DRow[9];
      Int desc_NgNg2D[9];
      Int nprow1, npcol1, myrow1, mycol1, info1;
      Int nprow2, npcol2, myrow2, mycol2, info2;
      // Int ncolsNgNe2D, nrowsNgNe2D, lldNgNe2D;
      Int nrowsNgNg1D, ncolsNgNg1D, lldNgNg1D;
      Int nrowsNgNg2D, ncolsNgNg2D, lldNgNg2D;
      nprow1 = mpisize;
      npcol1 = 1;
      Cblacs_get(0, 0, &contxt1);
      Cblacs_gridinit(&contxt1, "C", nprow1, npcol1);
      Cblacs_gridinfo(contxt1, &nprow1, &npcol1, &myrow1, &mycol1);
      Int BlockSizeScaLAPACK = 32;
      Int n1 = matrixdim / mpisize;

      if (contxt1 >= 0)
      {
        nrowsNgNg1D = SCALAPACK(numroc)(&matrixdim, &n1, &myrow1, &I_ZERO, &nprow1);
        ncolsNgNg1D = SCALAPACK(numroc)(&matrixdim, &matrixdim, &mycol1, &I_ZERO, &npcol1);
        lldNgNg1D = std::max(nrowsNgNg1D, 1);
      }
      SCALAPACK(descinit)
      (desc_NgNg1DRow, &matrixdim, &matrixdim, &n1, &matrixdim, &I_ZERO,
       &I_ZERO, &contxt1, &lldNgNg1D, &info1);
      if (info1 < 0)
      {
        std::ostringstream msg;
        msg << "descinit1: logic error. Info = " << info1 << std::endl;
        ErrorHandling(msg.str().c_str());
      }
      else if (info1 > 0)
      {
        std::ostringstream msg;
        msg << "descinit1: runtime error. Info = " << info1 << std::endl;
        ErrorHandling(msg.str().c_str());
      }
      Int numProcScaLAPACK = mpisize;
      Cblacs_get(0, 0, &contxt2);
      for (Int i = IRound(sqrt(double(numProcScaLAPACK))); i <= numProcScaLAPACK; i++)
      {
        nprow2 = i;
        npcol2 = numProcScaLAPACK / nprow2;
        if ((nprow2 >= npcol2) && (nprow2 * npcol2 == numProcScaLAPACK))
          break;
      }
      IntNumVec pmap2(numProcScaLAPACK);
      for (Int i = 0; i < numProcScaLAPACK; i++)
      {
        pmap2[i] = i;
      }
      Cblacs_gridmap(&contxt2, &pmap2[0], nprow2, nprow2, npcol2);
      Int mb2 = BlockSizeScaLAPACK;
      Int nb2 = BlockSizeScaLAPACK;
      if (contxt2 >= 0)
      {
        Cblacs_gridinfo(contxt2, &nprow2, &npcol2, &myrow2, &mycol2);
        nrowsNgNg2D = SCALAPACK(numroc)(&matrixdim, &mb2, &myrow2, &I_ZERO, &nprow2);
        ncolsNgNg2D = SCALAPACK(numroc)(&matrixdim, &nb2, &mycol2, &I_ZERO, &npcol2);
        lldNgNg2D = std::max(nrowsNgNg2D, 1);
      }
      scalapack::ScaLAPACKMatrix<Real> square_mat_scala;
      scalapack::ScaLAPACKMatrix<Real> eigvecs_scala;
      scalapack::Descriptor desc_wrapper;

      desc_wrapper.Init(matrixdim, matrixdim, mb2, nb2, I_ZERO, I_ZERO, contxt2, lldNgNg2D);
      square_mat_scala.SetDescriptor(desc_wrapper);

      size_t local_size = (size_t)nrowsNgNg2D * ncolsNgNg2D;
      square_mat_scala.LocalMatrix().resize(local_size);

      eigvecs_scala.SetDescriptor(desc_wrapper);
      eigvecs_scala.LocalMatrix().resize(local_size);
      SCALAPACK(descinit)
      (desc_NgNg2D, &matrixdim, &matrixdim, &mb2, &nb2, &I_ZERO,
       &I_ZERO, &contxt2, &lldNgNg2D, &info2);
      if (info2 < 0)
      {
        std::ostringstream msg;
        msg << "descinit2: logic error. Info = " << info2 << std::endl;
        ErrorHandling(msg.str().c_str());
      }
      else if (info2 > 0)
      {
        std::ostringstream msg;
        msg << "descinit2: runtime error. Info = " << info2 << std::endl;
        ErrorHandling(msg.str().c_str());
      }
      IntNumVec IPIV(nrowsNgNg2D + mb2);
      Int info;
      GetTime(timeStaMPI);
      SCALAPACK(pdgemr2d)
      (&matrixdim, &matrixdim, HvcLocalT.Data(), &I_ONE, &I_ONE, desc_NgNg1DRow,
       square_mat_scala.LocalMatrix().data(), &I_ONE, &I_ONE, desc_NgNg2D, &contxt1);
      GetTime(timeEndMPI);
      timeMPI = timeMPI + timeEndMPI - timeStaMPI;
      Int numKeep = matrixdim;
      char uplo = 'U';
      std::vector<Real> temp_eigs(numKeep);
      Real timeSta, timeEnd;
      GetTime(timeSta);

      scalapack::Syevd(uplo, square_mat_scala, temp_eigs, eigvecs_scala);
      GetTime(timeEnd);
      GetTime(timeEndSyevd);
      statusOFS << "Time for  Complete the diagonalization of the Hamiltonian = " << timeEndSyevd - timeStaSyevd << "  [s]" << std::endl;
      DblNumVec eigValS(numKeep);
      for (Int i = 0; i < numKeep; i++)
        eigValS[i] = temp_eigs[i] * ry2ev;
      //      printCpx(eigValS, psiOFS1);
      statusOFS << "Time for Syevd = " << timeEnd - timeSta << " [s]" << std::endl;
      timeSyevd=timeSyevd+timeEnd - timeSta;
      if (contxt1 >= 0)
      {
        Cblacs_gridexit(contxt1);
      }
      if (contxt2 >= 0)
      {
        Cblacs_gridexit(contxt2);
      }
      if( esdfParam.isOutputExcitationEnergy)
      {
        statusOFS << std::endl
                  << "Output BSE excitation energy" << std::endl
                  << std::endl;
        for (Int i = 0; i < nvcbands; i++)
        {
          statusOFS << "excitation# = " << i << "      " << "eigValS = " << eigValS[i] << "eV" << std::endl;
        }
      }


      statusOFS << "Total Time for Khatri-Rao product         = " << timeKR << "  [s]" << std::endl;
      statusOFS << "Total Time for FFT         = " << timeFFT << "  [s]" << std::endl;
      statusOFS << "Total Time for Gemm      = " << timeGemm << "  [s]" << std::endl;
      statusOFS << "Total Time for inverse         = " << timeinverse << "  [s]" << std::endl;
      statusOFS << "Total Time for MPI       = " << timeMPI << "  [s]" << std::endl;
      statusOFS << "Total Time for Lacpy         = " << timeLacpy << "  [s]" << std::endl;
      statusOFS << "Total Time for Syevd         = " << timeSyevd << "  [s]" << std::endl;
    }
  }
}
