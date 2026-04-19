import numpy as np
from readin import *
import shutil
from finterp import fft_interp_3d
from tqdm import tqdm
import time

def plot_bloch_state(iband, nr, scaling, poscar_file='POSCAR'):

    nx, ny, nz = nr[0], nr[1], nr[2]
    ntot = nx * ny * nz

    poscar = read_poscar(poscar_file)
    psi = np.loadtxt(f"wavefun_{iband}.txt").flatten()
    psi = psi.reshape((nx,ny,nz),order='F')
    if scaling > 1:
        nx = nx * scaling
        ny = ny * scaling
        nz = nz * scaling
        psi = fft_interp_3d(psi, scale_factor=scaling, target_shape=None, real=True)
    psi2 = np.abs(psi)**2

    out_filename = f'wavefun_{iband}.vasp'
    shutil.copyfile(poscar_file, out_filename)

    with open(out_filename, 'a') as f:
        f.write(f'\n{nx} {ny} {nz}\n')
        # 按原顺序输出：z 最外层，y 中层，x 内层
        for iz in range(nz):
            for iy in range(ny):
                for ix in range(nx):
                    f.write(f'{psi2[ix, iy, iz]:.12f} ')
    print(f'已生成文件 {out_filename}')


def plot_bse_state(iexciton, nr, scaling, hole_pos, nv, nc, poscar_file='POSCAR'):
    print('read bse')
    start = time.perf_counter()
    bsevec =  np.loadtxt(f'exciton_{iexciton}.txt').flatten()
    normbse = np.linalg.norm(bsevec)
    bsevec = bsevec/normbse
    print(f"bse norm is {normbse}, normalized")
    end = time.perf_counter()
    print(f"读取exciton耗时: {end - start:.6f} 秒")

    n1, n2, n3 = nr[0], nr[1], nr[2]
    x = np.arange(n1) - (np.arange(n1) >= n1 / 2) * n1
    y = np.arange(n2) - (np.arange(n2) >= n2 / 2) * n2
    z = np.arange(n3) - (np.arange(n3) >= n3 / 2) * n3
    I, J, K = np.meshgrid(x, y, z, indexing='ij')
    gxyz = np.column_stack([I.ravel(order='F'), J.ravel(order='F'), K.ravel(order='F')])

    print(f"读取POSCAR，初始化激子分布")
    start = time.perf_counter()
    poscar = read_poscar(poscar_file)
    psire = np.zeros([n1 * scaling, n2 * scaling, n3 * scaling],dtype=complex)
    vol = np.abs(np.linalg.det(np.array(poscar['lattice_vectors'])))
    print(f"Vol={vol}")
    end = time.perf_counter()
    print(f"Init耗时: {end - start:.6f} 秒") 

    print(f"预加载WAVEFUNCTION")
    start = time.perf_counter()
    # valence
    file_paths = [f'wavefun_{i+1}.txt' for i in range(nv)]
    v_cache = np.column_stack([np.loadtxt(f) for f in tqdm(file_paths, desc="Reading valence files")])

    # conduction
    file_paths = [f'wavefun_{i+nv+1}.txt' for i in range(nc)]
    c_cache = np.column_stack([np.loadtxt(f) for f in tqdm(file_paths, desc="Reading conduction files")])
    end = time.perf_counter()
    print(f"Cache耗时: {end - start:.6f} 秒")

    print(f'start wavefuns')
    for iv in tqdm(range(nv), desc="Processing valence bands"):
        iv_idx = nv - iv - 1
        normv = np.linalg.norm(v_cache[:,iv_idx])
        psiv = v_cache[:,iv_idx].reshape((n1,n2,n3),order='F') * np.sqrt(n1*n2*n3)/np.sqrt(vol)/normv

        psiv = np.fft.fftn(psiv).ravel(order='F') /n1/n2/n3
        psivr_at_select_pos = psiv.conjugate() @ np.exp(-1j * 2 * np.pi * gxyz @ np.array(hole_pos).transpose())

        for ic in range(nc):
            ic_idx = ic
            
            normc = np.linalg.norm(c_cache[:,ic_idx])
            psic = c_cache[:,ic_idx].reshape((n1,n2,n3),order='F') * np.sqrt(n1*n2*n3)/np.sqrt(vol)/normc

            if scaling == 1 :
                psire = psire + bsevec[iv * nc + ic] * psivr_at_select_pos * psic
            else:
                psic_interp = fft_interp_3d(psic, scale_factor=scaling, target_shape=None, real=True)
                psire = psire + bsevec[iv * nc + ic] * psivr_at_select_pos * psic_interp
    psire2 = vol * (np.abs(psire)**2) 
    # write files
    scaling_factor = poscar['scaling_factor']
    supercell = np.array(poscar['lattice_vectors'])
    atom_types = poscar['atom_types']
    atom_counts = poscar['atom_counts']
    coordinate_type = poscar['coordinate_type']
    positions = np.array(poscar['positions'])

    supercell_full = supercell
    out_filename = f'exciton{iexciton}.vasp'
    with open(out_filename, 'w+') as f:
        f.write(f'exciton {iexciton}\n')
        f.write(f'{scaling_factor}\n')
        f.write(f'{supercell_full[0][0]} {supercell_full[0][1]} {supercell_full[0][2]}\n')
        f.write(f'{supercell_full[1][0]} {supercell_full[1][1]} {supercell_full[1][2]}\n')
        f.write(f'{supercell_full[2][0]} {supercell_full[2][1]} {supercell_full[2][2]}\n')
        for item in atom_types:
            f.write(f'{item} ')
        f.write(f' X \n')
        for item in atom_counts:
            f.write(f'{item} ')
        f.write(f' 1 \n')
        f.write(f'{coordinate_type}\n')
        icount = 0
        for ityp in range(np.size(atom_counts,0)):
            for ic in range(atom_counts[ityp]):
                for i in range(3):
                    f.write(f'{positions[icount][i]} ')
                f.write(f'\n')
                icount += 1
        for i in range(3):
            f.write(f'{hole_pos[i]} ')
        f.write(f'\n')
        f.write(f'\n{n1} {n2} {n3}\n')
        for iz in range(nr[0] * scaling):
            for iy in range(nr[1] * scaling):
                for ix in range(nr[2] * scaling):
                    f.write(f'{psire2[ix, iy, iz]:.12f} ')
