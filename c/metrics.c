#include "metrics.h"

void metric_minkowski(const Dual q[4], const void* params, Dual g[10]) {
    (void)q; (void)params;
    for (int i = 0; i < 10; i++) g[i] = dual_constant(0);
    g[0] = dual_constant(-1); g[4] = g[7] = g[9] = dual_constant(1);
}

// g^{mu nu} = eta^{mu nu} - H l^mu l^nu with l^mu = (-1, l1, l2, l3)
static void kerr_schild_inverse(Dual H, Dual l1, Dual l2, Dual l3, Dual g[10]) {
    g[0] = dual_scalar_sub(-1, H);
    g[1] = dual_mul(H, l1);
    g[2] = dual_mul(H, l2);
    g[3] = dual_mul(H, l3);
    g[4] = dual_scalar_sub(1, dual_mul(H, dual_mul(l1, l1)));
    g[5] = dual_neg(dual_mul(H, dual_mul(l1, l2)));
    g[6] = dual_neg(dual_mul(H, dual_mul(l1, l3)));
    g[7] = dual_scalar_sub(1, dual_mul(H, dual_mul(l2, l2)));
    g[8] = dual_neg(dual_mul(H, dual_mul(l2, l3)));
    g[9] = dual_scalar_sub(1, dual_mul(H, dual_mul(l3, l3)));
}

void metric_schwarzschild(const Dual q[4], const void* params, Dual g[10]) {
    const SchwarzschildParams* P = params;
    Dual r2 = dual_add(dual_add(dual_mul(q[1], q[1]), dual_mul(q[2], q[2])), dual_mul(q[3], q[3]));
    Dual r = dual_sqrt(dual_add_scalar(r2, 1e-24));
    Dual H = dual_scalar_div(2 * P->M, r);
    kerr_schild_inverse(H, dual_div(q[1], r), dual_div(q[2], r), dual_div(q[3], r), g);
}

Dual kerr_r(Dual x, Dual y, Dual z, double a) {
    Dual rho2 = dual_add(dual_add(dual_mul(x, x), dual_mul(y, y)), dual_mul(z, z));
    Dual d = dual_add_scalar(rho2, -a * a);
    Dual disc = dual_add(dual_mul(d, d), dual_mul_scalar(dual_mul(z, z), 4 * a * a));
    Dual r2 = dual_mul_scalar(dual_add(d, dual_sqrt(dual_add_scalar(disc, 1e-30))), 0.5);
    return dual_sqrt(dual_add_scalar(r2, 1e-24));
}

void metric_kerr(const Dual q[4], const void* params, Dual g[10]) {
    const KerrParams* P = params;
    double a = P->a;
    Dual r = kerr_r(q[1], q[2], q[3], a), r2 = dual_mul(r, r), ra2 = dual_add_scalar(r2, a * a);
    Dual H = dual_div(dual_mul_scalar(dual_mul(r2, r), 2 * P->M),
                      dual_add(dual_mul(r2, r2), dual_mul_scalar(dual_mul(q[3], q[3]), a * a)));
    Dual l1 = dual_div(dual_add(dual_mul(r, q[1]), dual_mul_scalar(q[2], a)), ra2);
    Dual l2 = dual_div(dual_sub(dual_mul(r, q[2]), dual_mul_scalar(q[1], a)), ra2);
    kerr_schild_inverse(H, l1, l2, dual_div(q[3], r), g);
}

static Dual alc_shape(Dual r, const AlcubierreParams* P) {
    double n = 2 * tanh(P->sigma * P->R);
    Dual a = dual_tanh(dual_mul_scalar(dual_add_scalar(r,  P->R), P->sigma));
    Dual b = dual_tanh(dual_mul_scalar(dual_add_scalar(r, -P->R), P->sigma));
    return dual_div_scalar(dual_sub(a, b), n);
}

Dual vdb_B(Dual r, const AlcubierreParams* P) {
    if (P->alpha == 0 || r.f >= P->Rt + P->Dt) return dual_constant(1);
    if (r.f <= P->Rt) return dual_constant(1 + P->alpha);
    Dual w = dual_div_scalar(dual_scalar_sub(P->Rt + P->Dt, r), P->Dt);
    Dual wn1 = dual_pow(w, P->n - 1);
    return dual_add_scalar(dual_mul_scalar(dual_mul(wn1, dual_scalar_sub(P->n, dual_mul_scalar(w, P->n - 1))), P->alpha), 1);
}

void metric_alcubierre(const Dual q[4], const void* params, Dual g[10]) {
    const AlcubierreParams* P = params;
    Dual xs = dual_sub(q[1], dual_mul_scalar(q[0], P->v));
    Dual r2 = dual_add(dual_add(dual_mul(xs, xs), dual_mul(q[2], q[2])), dual_mul(q[3], q[3]));
    Dual r = dual_sqrt(dual_add_scalar(r2, 1e-24));
    Dual vf = dual_mul_scalar(alc_shape(r, P), P->v);
    Dual B = vdb_B(r, P), iB2 = dual_scalar_div(1, dual_mul(B, B)), Z = dual_constant(0);
    g[0] = dual_constant(-1); g[1] = dual_neg(vf); g[2] = Z; g[3] = Z;
    g[4] = dual_sub(iB2, dual_mul(vf, vf)); g[5] = Z; g[6] = Z;
    g[7] = iB2; g[8] = Z; g[9] = iB2;
}
