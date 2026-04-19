/*
/// @brief calculate GW approximation in pwdft
/// 
*/
#include "gw.hpp"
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
  void GW::Setup(Hamiltonian &ham, Spinor &psi, Fourier &fft, const Domain &dm)
  {

    MPI_Barrier(domain_.comm);
    int mpirank;
    MPI_Comm_rank(domain_.comm, &mpirank);
    int mpisize;
    MPI_Comm_size(domain_.comm, &mpisize);
    vxc_ = ham.Vxc();
    nspin_ = psi.NumComponent();
    ntot_ = psi.NumGridTotal();
    nstate_ = psi.NumStateTotal();
    Int nstate = psi.NumState();
    ntotFine_ = fft.domain.NumGridTotalFine();
    nv_oper_ = esdfParam.nv_oper;
    nv_ = ham.NumOccupiedState();
    nc_oper_ = esdfParam.nc_oper;
    nv_ener_ = esdfParam.nv_ener;
    nc_ener_ = esdfParam.nc_ener;
    n_ener_ = nv_ener_ + nc_ener_;
    n_oper_ = nc_oper_ + nv_oper_;
    eigVal_ = ham.EigVal();
    vcrank_ratio_ = esdfParam.vcrank_ratio;
    vsrank_ratio_ = esdfParam.vsrank_ratio;
    ssrank_ratio_ = esdfParam.ssrank_ratio;
    vol_ = dm.Volume();
    Real fac = 2.0;
    domain_ = dm;
    eVxc_gw_ = ham.EVxc();
    eVxc_gw_.Resize(nv_ener_ + nc_ener_);
    SetValue(eVxc_gw_, 0.0);
    int num_local_indexes = 0;
    int idx = 0;
    int start = nv_ - nv_ener_;
    int end = nv_ + nc_ener_;
    computeIdxNum(nv_ - nv_ener_, nv_ + nc_ener_, idx, num_local_indexes);

    DblNumVec XC_gw(num_local_indexes);
    SetValue(XC_gw, 0.0);

    IntNumVec displs(mpisize);
    IntNumVec recvCounts(mpisize);
    MPI_Allgather(&num_local_indexes, 1, MPI_INT, recvCounts.Data(), 1, MPI_INT, domain_.comm);
    displs[0] = 0;
    //   for (Int i = 0; i < ntotFine_; i++)
    //   {
    //      psiOFS1 <<std::fixed << std::setprecision(20)<< vxc_(i, 0) << std::endl;
    //  }
    for (int i = 1; i < mpisize; ++i)
    {
      displs[i] = displs[i - 1] + recvCounts[i - 1];
    }
    Int local_xcindex = 0;
    for (Int global_k = start; global_k < end; global_k++)
    {
      int target_rank = global_k % mpisize;
      int local_k = (global_k) / mpisize;
      if (mpirank == target_rank)
      {
        for (Int j = 0; j < nspin_; j++)
        {
          for (Int i = 0; i < ntot_; i++)
          {

            fft.inputComplexVec(i) = psi.Wavefun(i, j, local_k);
          }
          FFTWExecute(fft, fft.forwardPlan);
          SetValue(fft.outputComplexVecFine, Z_ZERO);
          for (Int i = 0; i < ntot_; i++)
          {
            fft.outputComplexVecFine(fft.idxFineGrid(i)) = fft.outputComplexVec(i) * sqrt(double(ntot_) / double(ntotFine_));
          }
          FFTWExecute(fft, fft.backwardPlanFine);

          for (Int i = 0; i < ntotFine_; i++)
          {
            XC_gw(local_xcindex) += ((fft.inputComplexVecFine(i) * std::conj(fft.inputComplexVecFine(i))).real()) * vxc_(i, 0) * fac;
          }
          local_xcindex++;
        }
      }
    }
    MPI_Barrier(domain_.comm);
    MPI_Gatherv(XC_gw.Data(), num_local_indexes, MPI_DOUBLE, eVxc_gw_.Data(), recvCounts.Data(), displs.Data(), MPI_DOUBLE, 0, domain_.comm);
    IntNumVec colsMapForward(n_ener_);
    if(esdfParam.ipTypeCoulomb_trunc != "box_truncation")
{
    fft.inputComplexVecFine.FreeData();
    fft.outputComplexVecFine.FreeData();
}
    vxc_.FreeData();

    if (mpirank == 0)
    {
      int start_tmp;
      for (Int i = 0; i < mpisize; i++)
      {
        start_tmp = displs[i];
        if (i < start % mpisize)
        {
          colsMapForward(start_tmp) = i + mpisize - start % mpisize;
        }
        else
        {
          colsMapForward(start_tmp) = i % mpisize - start % mpisize;
        }
        for (Int j = 0; j < recvCounts[i] - 1; j++)
        {
          start_tmp++;
          colsMapForward(start_tmp) = colsMapForward(start_tmp - 1) + mpisize;
        }
      }
      gw_ExchangeCols(colsMapForward, eVxc_gw_);
    }
  }


  
  void GW::FFTR2C(Fourier &fft, DblNumMat &psiphi, CpxNumMat &PsiPhi)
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

      // Positive Frequencies
      for (Int k = 0; k < n0; ++k)
      {
        for (Int j = 0; j < n1; ++j)
        {
          Int offset_src = k * n0_src + j * n1_src;
          Int offset_dst = k * n0_dst + j * n1_dst;
          blas::Copy(n2_half, src_ptr + offset_src, 1, dst_ptr + offset_dst, 1);
        }
      }

      // Negative Frequencies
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
 



  void GW::KR_product(DblNumMat &psiRow, Int n1, Int n2, Int sect_nbands, Int ntotLocal, std::string KR_type, DblNumMat &psiphiRow)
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

          Real energy_diff = eigVal_(j) - eigVal_(k);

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



  void GW::calculate_ws_distance(DblNumMat &adot, DblNumVec &trunc_shift, Int &ncell, DblNumVec &ws_dist)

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

  void GW::CalculateCoulomb(Fourier &fft, DblNumVec &Vcoul, Real &Vcoul0)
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
          // fft.gkk(i) *= 2;
          // Vcoul(i) = 8.0 * PI / fft.gkk(i) * (1 - cos(sqrt(fft.gkk(i)) * radius));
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
        // ws_dist_cpx(n) = Complex(ws_dist(n), 0.0);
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
        int gz = KGrid[2][k]; 
        for (int j = 0; j < Ny; ++j)
        {
          int gy = KGrid[1][j]; 
          for (int i = 0; i < Nx; ++i)
          {
            int gx = KGrid[0][i]; 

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
      statusOFS << "Vcoul0" << Vcoul0 << std::endl;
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

  IntNumVec GW::gw_getColsMapForward(int width)
  {
    int mpisize;
    MPI_Comm_size(domain_.comm, &mpisize);
    IntNumVec colsMapForward(width);
    Int widthBlocksize = width / mpisize;
    // Int heightBlocksize = width / mpisize;
    for (int j = 0; j < width; j++)
    {
      int colRankLocal;
      int colProcessorRank;
      if (j / (widthBlocksize + 1) < width % mpisize)
      {
        colRankLocal = (j - (widthBlocksize + 1) * (j / (widthBlocksize + 1))) % (widthBlocksize + 1);
        colProcessorRank = j / (widthBlocksize + 1);
      }
      else
      {
        colRankLocal = (j - (widthBlocksize + 1) * (width % mpisize)) % widthBlocksize;
        colProcessorRank = (j - (widthBlocksize + 1) * (width % mpisize)) / widthBlocksize + width % mpisize;
      }

      colsMapForward(j) = colRankLocal * mpisize + colProcessorRank;
    }
    return colsMapForward;
  }

  void GW::gw_ExchangeCols(IntNumVec colsMapForward, DblNumVec &input)
  {

    int col_index = 0;

    while (col_index < colsMapForward.m())
    {
      if (col_index == colsMapForward(col_index))
      {
        col_index++;
        continue;
      }
      double E_temp;
      // vector<double> tmp_vec(cnt);
      int tmp;
      while (col_index != colsMapForward(col_index))
      {
        if (col_index >= colsMapForward.m())
        {
          ErrorHandling("Error: unreasonable col_index");
        }
        E_temp = input(colsMapForward(col_index));
        // memcpy(tmp_vec.data, Ech(colsMapForward(col_index)), sizeof(double)* cnt);
        tmp = colsMapForward(colsMapForward(col_index));
        input(colsMapForward(col_index)) = input(col_index);

        // memcpy(matrix[colMap[col_index]].data(), matrix[col_index].data(), sizeof(double) * cnt);
        colsMapForward(colsMapForward(col_index)) = colsMapForward(col_index);
        input(col_index) = E_temp;
        // memcpy(matrix[col_index].data(), tmp_vec.data(), sizeof(double) * cnt);

        colsMapForward(col_index) = tmp;
      }
    }
  }
  void GW::gw_ExchangeCols(IntNumVec colsMapForward, DblNumMat &input)
  {
    int col_index = 0;
    const int cnt = input.m();

    while (col_index < colsMapForward.m())
    {
      if (col_index == colsMapForward(col_index))
      {
        col_index++;
        continue;
      }
      DblNumVec tmp_vec(cnt);
      int tmp;
      while (col_index != colsMapForward(col_index))
      {
        if (col_index >= colsMapForward.m())
        {
          ErrorHandling("Error: unreasonable col_index");
        }
        memcpy(tmp_vec.Data(), input.VecData(colsMapForward(col_index)), sizeof(double) * cnt);
        tmp = colsMapForward(colsMapForward(col_index));
        memcpy(input.VecData(colsMapForward(col_index)), input.VecData(col_index), sizeof(double) * cnt);
        colsMapForward(colsMapForward(col_index)) = colsMapForward(col_index);
        memcpy(input.VecData(col_index), tmp_vec.Data(), sizeof(double) * cnt);
        colsMapForward(col_index) = tmp;
      }
    }
  }
  void GW::computeIdxNum(int start, int end, int &idx, int &num_local_indexes)
  {
    int mpisize;
    MPI_Comm_size(domain_.comm, &mpisize);
    int mpirank;
    MPI_Comm_rank(domain_.comm, &mpirank);
    if ((start / mpisize + 1) * mpisize == (end / mpisize) * mpisize || (end - start) < mpisize)
    {
      num_local_indexes = 0;
    }
    else
    {
      num_local_indexes = (((end / mpisize) * mpisize - (start / mpisize + 1) * mpisize)) / mpisize;
    }

    if (mpirank >= start % mpisize)
    {
      num_local_indexes++;
    }
    if (mpirank < end % mpisize)
    {
      num_local_indexes++;
    }
    if (mpirank >= start % mpisize)
    {
      idx = (start / mpisize);
    }
    else
    {
      idx = (start / mpisize) + 1;
    }
  }
  template <typename F>
  void GW::printCpx(F &Mat, std::ostream &out)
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
  void GW::printCpxM(F &Mat, std::ostream &out)
  {
    Int r1 = Mat.m();
    Int r2 = Mat.n();
    out << r1 << std::endl;
    out << r2 << std::endl;
    for (int j = 0; j < r2; j++)
    {
      for (Int i = 0; i < r1; i++)
      {
        out << std::fixed << std::setprecision(20) << Mat(i, j) << std::endl;
      }
    }
    out.flush();
  }

  void GW::inverse(CpxNumMat &epsilonblock)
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

  void GW::CalculateGW_exact(Spinor &psi, Fourier &fft, const Domain &dm)
  {
    // calculate self-energy
    // the following are static-COHSEX
    Real timeSta;
    Real timeEnd;
    Real timeSta1;
    Real timeEnd1;
    Real timeSta2;
    Real timeEnd2;
    Real timeLacpy = 0.0;
    Real timeFFT = 0.0;
    Real timeGemm = 0.0;
    Real timeinverse = 0.0;
    Real timeMPI = 0.0;
    Real timesort = 0.0;
    Real timeKR = 0.0;
    // self energy time
    Real time_KR = 0;
    Real time_FFT = 0;
    Real timeStaAlltoall, timeEndAlltoall;
    Real timeStaFFT, timeEndFFT;
    Real timeStaKR, timeEndKR;
    Real time_Alltoall = 0;
    Real timeStacomputeEsx, timeEndcomputeEsx;
    Real timeStacomputeEch, timeEndcomputeEch;
    Real eps_ecut = esdfParam.epsilon_cutoff; // Energy cutoff for the dielectric matrix
    Real ry2ev = 13.60569253;
    std::string KR_type; // type of KR-product
    std::string Freq_Dep;
    statusOFS << "isechexact" << esdfParam.isechexact << std::endl;
    Freq_Dep = esdfParam.ipTypeFrequency_Dep;
    MPI_Barrier(domain_.comm);
    int mpirank;
    MPI_Comm_rank(domain_.comm, &mpirank);
    int mpisize;
    MPI_Comm_size(domain_.comm, &mpisize);

    DblNumVec Sigma(n_ener_);
    DblNumVec Eqp(n_ener_);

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
    // DblNumMat psiCol(ntot_, numStateNvc); // Save wavefun Col
    // SetValue(psiCol, 0.0);
    DblNumMat psiCol(ntot_, numStateNvc, false, psi.Wavefun().Data());
    // DblNumMat &psiCol.Data()=psi.Wavefun().Data();
    // lapack::Lacpy('A', ntot_, numStateNvc, psi.Wavefun().Data(), ntot_, psiCol.Data(), ntot_);
    blas::Scal(ntot_ * numStateNvc, sqrt(double(ntot_) / vol_), psiCol.Data(), 1);
    // psi.Wavefun().FreeData();
    DblNumMat psiRow(ntotLocal, n_oper_); 
    SetValue(psiRow, 0.0);
    GetTime(timeSta);
    AlltoallForward(psiCol, psiRow, domain_.comm);
    psi.Wavefun().Reset();
    // blas::Scal(ntotLocal * n_oper_, sqrt(double(ntot_) / vol_), psiRow.Data(), 1);
    //  printCpxM(psiRow,psiOFS);
    GetTime(timeEnd);
    // psiCol.FreeData();
    timeMPI = timeMPI + timeEnd - timeSta;
    statusOFS << "Time for AlltoallForward         = " << timeEnd - timeSta << " [s]" << std::endl;

    DblNumVec Vcoul(ntot_); // Coulomb interaction
    SetValue(Vcoul, 0.0);
    Int sendcounts_sum[mpisize];
    sendcounts_sum[0] = 0;
    Int nvcbands = nv_oper_ * nc_oper_;

    {
      GetTime(timeSta);
      Real Vcoul0 = 0.0;
      CalculateCoulomb(fft, Vcoul, Vcoul0);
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
      // printCpxM(psiphiRow,psiOFS1);
      GetTime(timeEnd);
      timeKR = timeKR + timeEnd - timeSta;

      statusOFS << "Time for Khatri-Rao product        = " << timeEnd - timeSta << "  [s]" << std::endl;

      GetTime(timeSta);
      AlltoallBackward(psiphiRow, psiphiCol, domain_.comm);
      GetTime(timeEnd);
      psiphiRow.FreeData();
      CpxNumMat PsiPhiCol(ntot_, numKrPthread); 
      SetValue(PsiPhiCol, Z_ZERO);
      timeMPI = timeMPI + timeEnd - timeSta;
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
      BSE::ComputeDistributedMMT(PsiPhiRow, epsilonblock, ntot_, domain_.comm, timeMPI, timeGemm, timeLacpy);
      PsiPhiRow.FreeData();
      blas::Scal(ntotLocal * ntot_, -1.0 / vol_, epsilonblock.Data(), 1);
      GetTime(timeEnd);
      statusOFS << "Time for CHI0                      = " << timeEnd - timeSta << "  [s]" << std::endl;

      GetTime(timeSta);
      long long row_offset = 0;
      int ntotLocal1 = ntot_ / mpisize;
      int remainder = ntot_ % mpisize;

      if (mpirank < remainder)
      {
        row_offset = (long long)mpirank * (ntotLocal1 + 1);
      }
      else
      {
        row_offset = (long long)remainder * (ntotLocal1 + 1) +
                     (long long)(mpirank - remainder) * ntotLocal1;
      }

      std::vector<double> row_Vcoul(ntotLocal);

#pragma omp parallel for schedule(static)
      for (int i = 0; i < ntotLocal; i++)
      {
        row_Vcoul[i] = -Vcoul(i + row_offset);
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
          col_ptr[i] *= row_Vcoul[i];
        }
      }

#ifdef _USE_OPENMP_
#pragma omp parallel for schedule(static)
#endif
      for (Int i = 0; i < ntotLocal; i++)
      {
        long long diag_col_idx = i + row_offset;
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
      //     printCpxM(epsilonblock,psiOFS);
      Vcoul(0) = Vcoul0;
      GetTime(timeSta);

      const double inv_vol = 1.0 / vol_;

      for (Int i = 0; i < ntotLocal; i++)
      {
        long long diag_col_idx = i + row_offset;
        if (diag_col_idx < ntot_)
        {
          epsilonblock(i, diag_col_idx) -= Z_ONE;
        }
      }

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
    // printCpxM(epsilonblock, psiOFS);

    Int numKrPthreadnv = n_ener_ / mpisize;

    if (mpirank < (n_ener_ % mpisize))
    {
      numKrPthreadnv++;
    }
    DblNumMat Esx_xlocal(n_ener_, numKrPthreadnv);
    SetValue(Esx_xlocal, 0.0);

    IntNumVec displs(mpisize);
    // DblNumVec Ech(n_ener_);
    // SetValue(Ech, 0.0);
    DblNumVec Ex(n_ener_);
    SetValue(Ex, 0.0);
    DblNumVec Esx_x(n_ener_);
    SetValue(Esx_x, 0.0);
    IntNumVec recvCounts(mpisize);
    GetTime(timeSta);
    MPI_Allgather(&numKrPthreadnv, 1, MPI_INT, recvCounts.Data(), 1, MPI_INT, domain_.comm);
    GetTime(timeEnd);
    timeMPI = timeMPI + timeEnd - timeSta;
    displs[0] = 0;
    for (int i = 1; i < mpisize; ++i)
    {
      displs[i] = displs[i - 1] + recvCounts[i - 1];
    }
    DblNumMat tmp_1(n_ener_, numKrPthreadnv);
    DblNumMat tmp_2(n_ener_, numKrPthreadnv);
    // double runTime = 0.0;
    // double runTime1 = 0.0;
    Int block_size = n_ener_ / mpisize;
    Int remainder = n_ener_ % mpisize;

    {

      KR_type = "vn";
      DblNumMat Exlocal(n_ener_, numKrPthreadnv);
      SetValue(Exlocal, 0.0);
      GetTime(timeStacomputeEsx);
      for (Int ii = nv_ - nv_oper_; ii < nv_; ii++)
      {
        DblNumMat psiphiRow(ntotLocal, n_ener_);
        SetValue(psiphiRow, 0.0);
        DblNumMat psiphiCol(ntot_, numKrPthreadnv);
        SetValue(psiphiCol, 0.0);
        GetTime(timeStaKR);
        KR_product(psiRow, nv_ener_, nc_ener_, ii, ntot_, KR_type, psiphiRow);
        GetTime(timeEndKR);
        time_KR = time_KR + (timeEndKR - timeStaKR);
        timeKR = timeKR + (timeEndKR - timeStaKR);
        GetTime(timeStaAlltoall);
        AlltoallBackward(psiphiRow, psiphiCol, domain_.comm);
        GetTime(timeEndAlltoall);
        psiphiRow.FreeData();
        CpxNumMat PsiPhiCol(ntot_, numKrPthreadnv); 
        SetValue(PsiPhiCol, Z_ZERO);
        time_Alltoall = time_Alltoall + (timeEndAlltoall - timeStaAlltoall);
        timeMPI = timeMPI + (timeEndAlltoall - timeStaAlltoall);
        //    blas::Scal(ntot_ * numKrPthreadnv, 1.0 / sqrt(vol_), psiphiCol.Data(), 1);
        GetTime(timeStaFFT);
        FFTR2C(fft, psiphiCol, PsiPhiCol); // change
        GetTime(timeEndFFT);
        psiphiCol.FreeData();

        time_FFT = time_FFT + (timeEndFFT - timeStaFFT);
        timeFFT = timeFFT + (timeEndFFT - timeStaFFT);

        CpxNumMat PsiPhiRow(ntotLocal, n_ener_); 
        SetValue(PsiPhiRow, Z_ZERO);
        GetTime(timeStaAlltoall);
        AlltoallForward(PsiPhiCol, PsiPhiRow, domain_.comm);
        GetTime(timeEndAlltoall);
        time_Alltoall = time_Alltoall + (timeEndAlltoall - timeStaAlltoall);
        timeMPI = timeMPI + (timeEndAlltoall - timeStaAlltoall);

        SetValue(tmp_1, 0.0);
        BSE::ATBCGEMM(PsiPhiRow, epsilonblock, PsiPhiCol, tmp_1, domain_.comm, timeMPI, timeGemm, timeLacpy);
        for (Int i = 0; i < numKrPthreadnv; i++)
        {
          for (Int j = 0; j < n_ener_; j++)
          {
            Esx_xlocal(j, i) += tmp_1(j, i);
          }
        }
        BSE::getVaux(domain_, ntotLocal, n_ener_, n_ener_, PsiPhiRow, PsiPhiRow, Vcoul, tmp_2, timeMPI, timeGemm);
        for (Int i = 0; i < numKrPthreadnv; i++)
        {
          for (Int j = 0; j < n_ener_; j++)
          {
            Exlocal(j, i) += tmp_2(j, i);
          }
        }
      }
      GetTime(timeEndcomputeEsx);
      statusOFS << "Time for Khatri-Rao product in computing Esx_x        = " << time_KR << "  [s]" << std::endl;
      statusOFS << "Time for FFT  in computing Esx_x      = " << time_FFT << "  [s]" << std::endl;
      statusOFS << "Time for Alltoall  in computing Esx_x      = " << time_Alltoall << "  [s]" << std::endl;
      statusOFS << "Time for computing Esx_x      = " << timeEndcomputeEsx - timeStacomputeEsx << "  [s]" << std::endl;

      DblNumVec Esx_xtmp(numKrPthreadnv);
      Int index = mpirank;
      for (Int i = 0; i < numKrPthreadnv; i++)
      {
        Esx_xtmp(i) = Esx_xlocal(index, i);
        index = index + mpisize;
      }
      GetTime(timeSta);
      MPI_Gatherv(Esx_xtmp.Data(), numKrPthreadnv, MPI_DOUBLE, Esx_x.Data(), recvCounts.Data(), displs.Data(), MPI_DOUBLE, 0, domain_.comm);
      GetTime(timeEnd);
      timeMPI = timeMPI + timeEnd - timeSta;
      DblNumVec Extmp(numKrPthreadnv);

      Int start_col;
      if (mpirank < remainder)
      {
        numKrPthreadnv = block_size + 1;
        start_col = mpirank * (block_size + 1);
      }
      else
      {
        numKrPthreadnv = block_size;
        start_col = remainder * (block_size + 1) + (mpirank - remainder) * block_size;
      }
      for (Int i = 0; i < numKrPthreadnv; i++)
      {
        Int global_col = start_col + i;
        if (global_col < n_ener_)
        {
          Extmp(i) = Exlocal(global_col, i);
        }
      }
      GetTime(timeSta);
      MPI_Gatherv(Extmp.Data(), numKrPthreadnv, MPI_DOUBLE, Ex.Data(), recvCounts.Data(), displs.Data(), MPI_DOUBLE, 0, domain_.comm);
      GetTime(timeEnd);
      timeMPI = timeMPI + timeEnd - timeSta;


      GetTime(timeStacomputeEch);
      Index3 &numGrid = fft.domain.numGrid;

      Int DIM = 3;
      std::vector<IntNumVec> KGrid(DIM);
      GetTime(timeSta);
      for (Int idim = 0; idim < DIM; idim++)
      {
        KGrid[idim].Resize(numGrid[idim]);

        for (Int i = 0; i <= numGrid[idim] / 2; i++)
        {
          KGrid[idim](i) = i;
        }
        for (Int i = numGrid[idim] / 2 + 1; i < numGrid[idim]; i++)
        {
          KGrid[idim](i) = (i - numGrid[idim]);
        }
      }

      const Int *kx_ptr = KGrid[0].Data();
      const Int *ky_ptr = KGrid[1].Data();
      const Int *kz_ptr = KGrid[2].Data();
      Int Nx = numGrid[0];
      Int Ny = numGrid[1];
      Int Nz = numGrid[2];

      int max_g[3];
      int min_g[3];
      max_g[0] = (Nx / 2);
      max_g[1] = (Ny / 2);
      max_g[2] = (Nz / 2);
      min_g[0] = -((Nx - 1) / 2);
      min_g[1] = -((Ny - 1) / 2);
      min_g[2] = -((Nz - 1) / 2);
      const int stride_z = Nx * Ny;
      const int stride_y = Nx;
      size_t grid_size = Nx * Ny * Nz;
      CpxNumVec V_CHg(grid_size);
      CpxNumVec V_CHg_local(grid_size);
      CpxNumVec V_CHr(grid_size);
      SetValue(V_CHr, Z_ZERO);
      SetValue(V_CHg, Z_ZERO);
      SetValue(V_CHg_local, Z_ZERO);
      size_t rows_per_proc = grid_size / mpisize;

      size_t base_rows = grid_size / mpisize;
      size_t remainder = grid_size % mpisize;
      size_t row_start, row_end;
      if (mpirank < remainder)
      {
        row_start = mpirank * (base_rows + 1);
        row_end = row_start + (base_rows + 1);
      }
      else
      {
        row_start = remainder * (base_rows + 1) + (mpirank - remainder) * base_rows;
        row_end = row_start + base_rows;
      }

      for (size_t j = 0; j < grid_size; ++j)
      {
        int jx = j % Nx;
        int jy = (j / Nx) % Ny;
        int jz = j / stride_z;
        Int shift_x = KGrid[0](jx);
        Int shift_y = KGrid[1](jy);
        Int shift_z = KGrid[2](jz);
        for (Int iz = 0; iz < Nz; ++iz)
        {
          Int target_z = KGrid[2](iz) + shift_z;
          if (target_z < min_g[2] || target_z > max_g[2])
            continue;
          Int idx_z = (Int)target_z % Nz;
          if (idx_z < 0)
            idx_z += Nz;
          int offset_src_z = idx_z * stride_z;
          int offset_dst_z = iz * stride_z;
          for (Int iy = 0; iy < Ny; ++iy)
          {
            Int target_y = KGrid[1](iy) + shift_y;
            if (target_y < min_g[1] || target_y > max_g[1])
              continue;
            Int idx_y = (Int)target_y % Ny;
            if (idx_y < 0)
              idx_y += Ny;
            int offset_src_y = idx_y * stride_y;
            int offset_dst_y = iy * stride_y;
            for (Int ix = 0; ix < Nx; ++ix)
            {
              Int target_x = KGrid[0](ix) + shift_x;
              if (target_x >= min_g[0] && target_x <= max_g[0])
              {
                int idx_x = (Int)target_x % Nx;
                if (idx_x < 0)
                  idx_x += Nx;

                int src_idx = idx_x + offset_src_y + offset_src_z;
                if (src_idx >= row_start && src_idx < row_end)
                {
                  int dst_idx = ix + offset_dst_y + offset_dst_z;
                  int local_row_idx = src_idx - row_start;
                  V_CHg_local(dst_idx) += 0.5 * epsilonblock(local_row_idx, j);
                }
              }
            }
          }
        }
      }
      GetTime(timeEnd);
      statusOFS << "Time for V_CHg_local      = " << timeEnd - timeSta << "  [s]" << std::endl;

      GetTime(timeSta);
      MPI_Allreduce(V_CHg_local.Data(), V_CHg.Data(), grid_size, MPI_DOUBLE_COMPLEX, MPI_SUM, MPI_COMM_WORLD);
      GetTime(timeEnd);
      timeMPI = timeMPI + timeEnd - timeSta;
      GetTime(timeStaFFT);
      SetValue(fft.inputComplexVec, Z_ZERO);
      blas::Copy(ntot_, V_CHg.Data(), 1, fft.outputComplexVec.Data(), 1); 


      FFTWExecute(fft, fft.backwardPlan);

      blas::Copy(ntot_, fft.inputComplexVec.Data(), 1, V_CHr.Data(), 1);

      GetTime(timeEndFFT);
      timeFFT = timeFFT + (timeEndFFT - timeStaFFT);
      statusOFS << "Time for V_CHr      = " << timeEndFFT - timeStaFFT << "  [s]" << std::endl;

      DblNumVec Echexacttemp(numStateNvc);
      DblNumVec Echexact(n_ener_);
      V_CHg.FreeData();
      psi.Wavefun().Resize(ntot_, 1, numStateNvc);
      psiCol.SetData(ntot_, numStateNvc, false, psi.Wavefun().Data());
      GetTime(timeSta);
      AlltoallBackward(psiRow, psiCol, domain_.comm);
      GetTime(timeEnd);
      timeMPI = timeMPI + timeEnd - timeSta;
      psiRow.Reset();
      // DblNumVec V_CHrreal(ntot_);
      // for(int i=0;i<ntot_;i++)
      //{
      //  V_CHrreal(i)=V_CHr(i).real();}
      double fac1 = vol_ * vol_ / ntot_;
      for (int i = 0; i < numStateNvc; i++)
      {
        double atemp = 0.0;
        for (int j = 0; j < ntot_; j++)
        {
          atemp += psiCol(j, i) * psiCol(j, i) * V_CHr(j).real();
        }
        Echexacttemp(i) = atemp * fac1;
      }
      GetTime(timeEndcomputeEch);

      if (!esdfParam.isBSE)
      {
        psi.Wavefun().Reset();
      }


      GetTime(timeSta);
      MPI_Gatherv(Echexacttemp.Data(), numKrPthreadnv, MPI_DOUBLE, Echexact.Data(), recvCounts.Data(), displs.Data(), MPI_DOUBLE, 0, domain_.comm);
      GetTime(timeEnd);
      timeMPI = timeMPI + timeEnd - timeSta;
      statusOFS << "Time for computing Ech      = " << timeEndcomputeEch - timeStacomputeEch << "  [s]" << std::endl;

      GetTime(timeSta);
      IntNumVec colsMapForward(n_ener_);
      colsMapForward = gw_getColsMapForward(n_ener_);

      gw_ExchangeCols(colsMapForward, Echexact);

      gw_ExchangeCols(colsMapForward, Esx_x);
      GetTime(timeEnd);
      timesort = timesort + timeEnd - timeSta;
      for (Int i = 0; i < Eqp.m(); i++)
      {
        eigVal_(nv_ - nv_ener_ + i) = eigVal_(nv_ - nv_ener_ + i) * ry2ev * 2;
        Esx_x(i) = (-Esx_x(i) * ry2ev);
        Ex(i) = (-Ex(i) * ry2ev);
        Echexact(i) = (Echexact(i) * ry2ev);
        eVxc_gw_(i) = eVxc_gw_(i) * ry2ev;
        Sigma(i) = Esx_x(i) + Ex(i) + Echexact(i);
        Eqp(i) = Sigma(i) - eVxc_gw_(i) + eigVal_(nv_ - nv_ener_ + i);
      }
      GetTime(timeSta);
      MPI_Bcast(Eqp.Data(), Eqp.m(), MPI_DOUBLE, 0, domain_.comm);
      GetTime(timeEnd);
      timeMPI = timeMPI + timeEnd - timeSta;
 
      if (mpirank == 0)
      {
        PrintBlock(statusOFS, "GW Result");
       if(esdfParam.isOutputExcitationEnergy)
       { 
       for (Int i = 0; i < Eqp.m(); i++)
        {
          Print(statusOFS,
                "band#    = ", nv_ - nv_ener_ + i,
                "eigval = ", eigVal_(nv_ - nv_ener_ + i),
                "Ex   = ", Ex(i),
                "Esx_x   = ", Esx_x(i),
                "Ech  = ", Echexact(i),
                "Vxc = ", eVxc_gw_(i),
                "Sigma = ", Sigma(i),
                "Eqp =", Eqp(i));
        }
        }
        statusOFS << std::endl;
        statusOFS << "the quasiparticle band gap is " << Eqp(nv_ener_) - Eqp(nv_ener_ - 1) << " eV " << std::endl;
        statusOFS << "Total Time for Khatri-Rao product         = " << timeKR << "  [s]" << std::endl;
        statusOFS << "Total Time for FFT         = " << timeFFT << "  [s]" << std::endl;
        statusOFS << "Total Time for Gemm         = " << timeGemm << "  [s]" << std::endl;
        statusOFS << "Total Time for Lacpy         = " << timeLacpy << "  [s]" << std::endl;
        statusOFS << "Total Time for inverse         = " << timeinverse << "  [s]" << std::endl;
        statusOFS << "Total Time for MPI         = " << timeMPI << "  [s]" << std::endl;
        statusOFS << "Total Time for sort         = " << timesort << "  [s]" << std::endl;
      }

      for (Int i = 0; i < n_ener_; i++)
      {
        Eqp(i) = Eqp(i) / (2.0 * ry2ev);
      }
      eigVal_ = Eqp;
    }
  }
}
