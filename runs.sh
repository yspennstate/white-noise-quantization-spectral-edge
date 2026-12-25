#!/bin/sh
# The sampling runs behind the figures, as model:k:samples:seconds[:h]. A run stops at whichever limit comes first.
# cp1 is CP^1, cp2 is CP^2, p2 is (CP^1)^2 and p3 is (CP^1)^3.
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore
T=900
A=""; for k in 15 31 63 127 255; do A="$A cp1:$k:20000:$T"; done
A="$A cp1:511:10000:$T"
for k in 15 31 63 127 255 511; do A="$A cp1:$k:3000:600:h"; done
A="$A cp1:1023:8000:$T cp1:2047:5000:$T cp1:4095:3000:$T"
B=""; for k in 6 10 16; do B="$B cp2:$k:20000:$T"; done
B="$B cp2:24:8000:$T cp2:32:6000:$T"
for k in 6 10 16 24; do B="$B cp2:$k:2000:600:h"; done
B="$B cp2:44:4000:$T cp2:8:300000:600 cp2:14:150000:900"
for k in 5 9 15; do B="$B p3:$k:2000:400:h"; done
C=""; for k in 5 9 15; do C="$C p2:$k:20000:$T"; done
C="$C p2:23:6000:$T p2:31:5000:$T"
for k in 5 9 15 23; do C="$C p2:$k:2000:600:h"; done
C="$C p3:3:20000:$T p3:5:20000:$T p3:7:8000:$T p3:9:5000:$T p3:11:2000:$T p2:44:2000:$T p2:63:600:1500 p3:15:600:1500"
for r in "$A" "$B" "$C"; do python3 run_top.py $r; done
