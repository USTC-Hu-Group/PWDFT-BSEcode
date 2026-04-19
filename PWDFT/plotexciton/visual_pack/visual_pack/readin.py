import re
import numpy as np

def read_poscar(filename):
    def skip_comments(f):
        while True:
            line = f.readline()
            if not line:  # 文件结束
                raise ValueError("文件格式错误：提前结束")
            line = line.strip()
            if line and not line.startswith('#'):
                return line

    with open(filename, 'r') as f:
        try:
            # 1. 系统名称
            poscar = {}
            poscar['system_name'] = skip_comments(f)

            # 2. 缩放因子
            line = skip_comments(f)
            poscar['scaling_factor'] = float(line)

            # 3. 晶格矢量（3行）
            lattice = []
            for _ in range(3):
                line = skip_comments(f)
                lattice.append([float(x) for x in line.split()])
            poscar['lattice_vectors'] = lattice

            # 4. 原子种类名称（第六行）
            line = skip_comments(f)
            tokens = line.split()
            # 判断是元素名称还是直接是数量
            if all(token.replace('.', '', 1).isdigit() for token in tokens):
                # 第六行全是数字，视为原子数量，元素名称缺失
                atom_counts = [int(x) for x in tokens]
                n_types = len(atom_counts)
                atom_types = [f'Element{i+1}' for i in range(n_types)]
                poscar['atom_types'] = atom_types
                poscar['atom_counts'] = atom_counts
            else:
                # 第六行是元素名称
                poscar['atom_types'] = tokens
                # 第七行是每种原子的数量
                line = skip_comments(f)
                counts = [int(x) for x in line.split()]
                if not counts:
                    raise ValueError("原子数量行解析错误")
                poscar['atom_counts'] = counts

            # 5. 坐标类型
            line = skip_comments(f).lower()
            if 'cart' in line:
                poscar['coordinate_type'] = 'Cartesian'
            elif 'direct' in line:
                poscar['coordinate_type'] = 'Direct'
            else:
                raise ValueError(f"无法识别坐标类型: {line}")

            # 6. 读取原子坐标
            total_atoms = sum(poscar['atom_counts'])
            positions = []
            for i in range(total_atoms):
                line = skip_comments(f)
                while line and line.startswith('#'):
                    line = f.readline().strip()
                data = [float(x) for x in line.split()]
                if len(data) != 3:
                    raise ValueError(f"坐标行格式错误，第 {i+1} 行")
                positions.append(data)
            poscar['positions'] = positions

        except Exception as e:
            # 确保文件在异常时正确关闭（with 已自动处理）
            raise e

    return poscar
