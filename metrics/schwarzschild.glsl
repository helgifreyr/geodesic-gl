#ifndef METRIC_SCHWARZSCHILD_GLSL
#define METRIC_SCHWARZSCHILD_GLSL
// ---------------------------------------------------------------------------
// Schwarzschild black hole of mass M at the origin, in Cartesian Kerr-Schild
// coordinates (regular at the horizon, so rays can be followed straight in):
//
//   g_{mu nu} = eta_{mu nu} + H l_mu l_nu,   H = 2M / r,   l_mu = (1, x/r, y/r, z/r)
//
// l is null, which makes the inverse just as simple:
//   g^{mu nu} = eta^{mu nu} - H l^mu l^nu,   l^mu = (-1, x/r, y/r, z/r).
//
// The shortest example of a metric file: one function, metric_ginv.
// Ingoing coordinates: a ray traced backwards toward the hole creeps up on r = 2M
// with growing momentum instead of crossing it (see kerr.glsl).
// Units G = c = 1. Horizon at r = 2M, photon sphere at r = 3M, and light
// passing with impact parameter b < 3 sqrt(3) M is captured.
// ---------------------------------------------------------------------------
uniform float bh_M;   // mass

void metric_ginv(Dual q[4], out Dual g[10]) {
    Dual r2 = dual_add(dual_add(dual_mul(q[1], q[1]), dual_mul(q[2], q[2])), dual_mul(q[3], q[3]));
    Dual r  = dual_sqrt(dual_add_scalar(r2, 1e-12));
    Dual H  = dual_scalar_div(2.0 * bh_M, r);
    Dual l1 = dual_div(q[1], r), l2 = dual_div(q[2], r), l3 = dual_div(q[3], r);
    g[0] = dual_scalar_sub(-1.0, H);                       // -1 - H (-1)(-1)
    g[1] = dual_mul(H, l1);                                // -H (-1) l1
    g[2] = dual_mul(H, l2);
    g[3] = dual_mul(H, l3);
    g[4] = dual_scalar_sub(1.0, dual_mul(H, dual_mul(l1, l1)));
    g[5] = dual_neg(dual_mul(H, dual_mul(l1, l2)));
    g[6] = dual_neg(dual_mul(H, dual_mul(l1, l3)));
    g[7] = dual_scalar_sub(1.0, dual_mul(H, dual_mul(l2, l2)));
    g[8] = dual_neg(dual_mul(H, dual_mul(l2, l3)));
    g[9] = dual_scalar_sub(1.0, dual_mul(H, dual_mul(l3, l3)));
}

float metric_horizon_radius() { return 2.0 * bh_M; }
float metric_radius(vec3 x) { return length(x); }

#endif
