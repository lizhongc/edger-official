# Notices

edger is distributed under the GNU General Public License, version 2 or (at your option) any later version (`LICENSE`), the licence of edgeR and limma.

edger contains code from the projects below.
Their files are vendored unchanged except, in C files, for `#include` lines; `csrc/libedger/VENDORED.sha256` lists every vendored file with its origin and checksums.
The components below remain the property of their copyright holders and are included under their licences.

| Component | Where in edger | Licence | Copyright holders |
|---|---|---|---|
| edgeR 5.0.0 (Bioconductor 3.24): C kernels, `lowess.f`, `spline.f`, `locfit_lite.c` | `csrc/libedger/src/`, `csrc/libedger/src/fortran/` | GPL (>= 2) | the edgeR authors: Yunshun Chen, Lizhong Chen, Aaron TL Lun, Davis J McCarthy, Pedro Baldoni, Matthew E Ritchie, Belinda Phipson, Yifang Hu, Xiaobei Zhou, Mark D Robinson, Gordon K Smyth |
| limma 4.0.0 (Bioconductor 3.24): `weighted_lowess.c` | `csrc/libedger/src/` | GPL (>= 2) | the limma authors (Gordon K Smyth et al.) |
| R 4.6.1: nmath (math library), excerpts of `src/main` (arithmetic, sorting, `pretty`), stats `lowess`, LINPACK QR routines, and header blocks | `csrc/libedger/src/`, `csrc/libedger/src/nmath/`, `csrc/libedger/src/fortran/linpack/` | GPL (>= 2) | The R Core Team; The R Foundation; Ross Ihaka; Robert Gentleman; Morten Welinder |
| Netlib BLAS and LAPACK 3.12.1 (the routines used) | `csrc/libedger/src/fortran/blas/`, `csrc/libedger/src/fortran/lapack/` | modified BSD (`LICENSE-LAPACK`) | The University of Tennessee and The University of Tennessee Research Foundation; The University of California Berkeley; The University of Colorado Denver |

The Python code ports the R code of edgeR 5.0.0, limma 4.0.0 and statmod (`logmdigamma`), and R's colour table and base-graphics layout rules for the plots; it is distributed under the same licence.
