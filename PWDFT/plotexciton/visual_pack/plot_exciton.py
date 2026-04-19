#!/bin/python
import sys
sys.path.append(r"/public/home/xiongyf/2026/visualbse/visual_pack/")
from plot_and_write_density import *

nr = [78,78,78]
#plot_bloch_state(iband=500, nr=nr, scaling=1, poscar_file='POSCAR')

#plot_bloch_state(iband=498, nr=nr, scaling=1, poscar_file='POSCAR')

#plot_bloch_state(iband=499, nr=nr, scaling=1, poscar_file='POSCAR')

#plot_bloch_state(iband=501, nr=nr, scaling=1, poscar_file='POSCAR')

#plot_bloch_state(iband=502, nr=nr, scaling=1, poscar_file='POSCAR')

#plot_bloch_state(iband=503, nr=nr, scaling=1, poscar_file='POSCAR')
plot_bse_state(iexciton=1, nr=nr, scaling=1, hole_pos=[0.61,0.5,0.4], nv=499, nc=499, poscar_file='POSCAR')
