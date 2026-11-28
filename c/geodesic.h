#ifndef GEODESIC_GL_GEODESIC_H
#define GEODESIC_GL_GEODESIC_H
// geodesic-gl CPU reference: the same algorithms as glsl/geodesic.glsl,
// glsl/rk45.glsl and glsl/tao.glsl, in double precision. Use it to test a
// metric before putting it on the GPU, and as ground truth for the shader.
// The approach (geodesics from the Hamiltonian, metric derivatives by forward-mode
// automatic differentiation, Tao's symplectic integrator) follows FANTASY:
//   P. Christian & C.-k. Chan, ApJ 909, 67 (2021), arXiv:2010.02237.
#include "dual.h"

// A metric: the inverse metric g^{mu nu} at the event q, packed symmetric
//   0:g00 1:g01 2:g02 3:g03 4:g11 5:g12 6:g13 7:g22 8:g23 9:g33
// written with Dual arithmetic; params is passed through untouched.
typedef void (*GeoMetricFn)(const Dual q[4], const void* params, Dual g[10]);
typedef struct { GeoMetricFn ginv; const void* params; } GeoMetric;

void   geo_ginv_at(const GeoMetric* m, const double q[4], Dual g[10]);
double geo_hamiltonian(const GeoMetric* m, const double q[4], const double p[4]);
void   geo_velocity(const GeoMetric* m, const double q[4], const double p[4], double k[4]);
void   geo_rhs(const GeoMetric* m, const double q[4], const double p[4], double dq[4], double dp[4]);
// past-directed null momentum seen by the Eulerian observer at q looking along dir
void   geo_eulerian_momentum(const GeoMetric* m, const double q[4], const double dir[3], double p[4]);
void   geo_renormalise(double p[4], double* log_scale);

// Dormand-Prince 5(4): returns the error ratio (<= 1: accept nq, np)
double geo_rk45_try(const GeoMetric* m, const double q[4], const double p[4], double h, double tol,
                    double nq[4], double np[4]);
double geo_rk45_next_h(double h, double err);
// convenience: one accepted step, adapting *h; returns the step actually taken
double geo_rk45_step(const GeoMetric* m, double q[4], double p[4], double* h, double tol);

// Tao's symplectic integrator: (q, p) is the solution, (x, y) Tao's extra copy
typedef struct { double q[4], p[4], x[4], y[4]; } GeoTao;
void geo_tao_init(GeoTao* s, const double q[4], const double p[4]);
void geo_tao_step2(const GeoMetric* m, GeoTao* s, double h, double omega);
void geo_tao_step4(const GeoMetric* m, GeoTao* s, double h, double omega);
void geo_tao_rescale(GeoTao* s, double* log_scale);

#endif
