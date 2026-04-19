import numpy as np


def fft_interp_3d(arr, scale_factor=None, target_shape=None, real=True):
    if arr.ndim != 3:
        raise ValueError("输入必须是三维数组")

    orig_shape = np.array(arr.shape, dtype=int)

    if target_shape is None:
        if scale_factor is None:
            raise ValueError("必须指定 scale_factor 或 target_shape")
        if np.isscalar(scale_factor):
            scale_factor = (scale_factor, scale_factor, scale_factor)
        else:
            scale_factor = np.asarray(scale_factor, dtype=int)
            if scale_factor.shape != (3,):
                raise ValueError("scale_factor 应为标量或长度为3的元组")
        target_shape = orig_shape * scale_factor
    else:
        target_shape = np.asarray(target_shape, dtype=int)
        if target_shape.shape != (3,):
            raise ValueError("target_shape 应为长度为3的元组")
        if np.any(target_shape < orig_shape):
            raise ValueError("目标形状各维度必须不小于原始形状")

    if np.array_equal(orig_shape, target_shape):
        return arr.copy()

    F = np.fft.fftn(arr)
    '''
    if real:
        F = np.fft.fftn(arr)
    else:
        F = np.fft.fftn(arr)
    '''
    F_new = np.zeros(target_shape, dtype=F.dtype)
    for i1 in range(2):
        if orig_shape[i1] % 2 == 0 :# 偶数
            start1=i1*orig_shape[0]//2
            end1=(i1+1)*orig_shape[0]//2
            slices1 = slice(start1,end1)
            slices1_interp = slice(target_shape[0]-orig_shape[0]//2 if i1 else 0,target_shape[0] if i1 else end1)
        else : # 奇数
            start1=i1*orig_shape[0]//2+i1
            end1=(i1+1)*orig_shape[0]//2+i1
            slices1 = slice(start1, end1)
            slices1_interp = slice(target_shape[0] - orig_shape[0] // 2 if i1 else 0,
                                   target_shape[0] if i1 else end1)

        for i2 in range(2):
            if orig_shape[i2] % 2 == 0:  # 偶数
                start2 = i2 * orig_shape[1] // 2
                end2 = (i2 + 1) * orig_shape[1] // 2
                slices2 = slice(start2, end2)
                slices2_interp = slice(target_shape[1] - orig_shape[1] // 2 if i2 else 0,
                                       target_shape[1] if i2 else end2)
            else:  # 奇数
                start2 = i2 * orig_shape[1] // 2 + i2
                end2 = (i2 + 1) * orig_shape[1] // 2 + i2
                slices2 = slice(start2, end2)
                slices2_interp = slice(target_shape[1] - orig_shape[1] // 2 if i2 else 0,
                                       target_shape[1] if i2 else end2)
            for i3 in range(2):
                if orig_shape[i3] % 2 == 0:  # 偶数
                    start3 = i3 * orig_shape[2] // 2
                    end3 = (i3 + 1) * orig_shape[2] // 2
                    slices3 = slice(start3, end3)
                    slices3_interp = slice(target_shape[2] - orig_shape[2] // 2 if i3 else 0,
                                           target_shape[2] if i3 else end3)
                else:  # 奇数
                    start3 = i3 * orig_shape[2] // 2 + i3
                    end3 = (i3 + 1) * orig_shape[2] // 2 + i3
                    slices3 = slice(start3, end3)
                    slices3_interp = slice(target_shape[2] - orig_shape[2] // 2 if i3 else 0,
                                           target_shape[2] if i3 else end3)
                F_new[slices1_interp,slices2_interp,slices3_interp] = F[slices1,slices2,slices3]

    interp_arr = np.fft.ifftn(F_new)
    scale = np.prod(target_shape) / np.prod(orig_shape)
    interp_arr = interp_arr * scale

    if real:
        interp_arr = np.real(interp_arr)

    return interp_arr