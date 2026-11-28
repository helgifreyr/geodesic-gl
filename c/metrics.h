#ifndef GEODESIC_GL_METRICS_H
#define GEODESIC_GL_METRICS_H
// CPU versions of the example metrics in metrics/*.glsl (same formulas).
#include "geodesic.h"

void metric_minkowski(const Dual q[4], const void* params, Dual g[10]);

typedef struct { double M; } SchwarzschildParams;
void metric_schwarzschild(const Dual q[4], const void* params, Dual g[10]);

typedef struct { double M, a; } KerrParams;
void metric_kerr(const Dual q[4], const void* params, Dual g[10]);
Dual kerr_r(Dual x, Dual y, Dual z, double a);

// alpha = 0: no Van Den Broeck pocket
typedef struct { double v, R, sigma, alpha, Rt, Dt, n; } AlcubierreParams;
void metric_alcubierre(const Dual q[4], const void* params, Dual g[10]);
Dual vdb_B(Dual r, const AlcubierreParams* P);

#endif
