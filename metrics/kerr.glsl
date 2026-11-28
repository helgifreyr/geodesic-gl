#ifndef METRIC_KERR_GLSL
#define METRIC_KERR_GLSL
// ---------------------------------------------------------------------------
// Kerr (rotating) black hole of mass M and spin a = J/M along +z, at the origin,
// in Cartesian Kerr-Schild coordinates (regular at the outer horizon):
//
//   g_{mu nu} = eta_{mu nu} + H l_mu l_nu,      g^{mu nu} = eta^{mu nu} - H l^mu l^nu
//   H   = 2 M r^3 / (r^4 + a^2 z^2)
//   l_mu = (1, (r x + a y)/(r^2 + a^2), (r y - a x)/(r^2 + a^2), z/r),   l^mu = (-l_0, l_i)
//   r   : the Boyer-Lindquist radius, from x^2 + y^2 + z^2 = r^2 + a^2 (1 - z^2/r^2):
//         r^2 = 1/2 (rho^2 - a^2 + sqrt((rho^2 - a^2)^2 + 4 a^2 z^2)),  rho^2 = x^2+y^2+z^2
//
// Outer horizon r+ = M + sqrt(M^2 - a^2). Spin along +z means light orbiting
// counter-clockwise seen from +z (positive L_z = x p_y - y p_x) is prograde.
// Inside r+ things get exotic (ring singularity at r = 0, z = 0); stop rays at
// the horizon. These are INGOING coordinates: they cover the future horizon but
// not the past one. A camera ray traced backwards toward the hole never crosses
// r+; it creeps up on it while its momentum grows exponentially. Rescale p
// (renormalise / tao_rescale) and treat r < 1.02 r+ or a huge blueshift as
// "fell in".
// ---------------------------------------------------------------------------
uniform float bh_M;   // mass
uniform float bh_a;   // spin, |a| <= M

Dual kerr_r(Dual x, Dual y, Dual z, float a) {
    Dual rho2 = dual_add(dual_add(dual_mul(x, x), dual_mul(y, y)), dual_mul(z, z));
    Dual d = dual_add_scalar(rho2, -a * a);
    Dual disc = dual_add(dual_mul(d, d), dual_mul_scalar(dual_mul(z, z), 4.0 * a * a));
    Dual r2 = dual_mul_scalar(dual_add(d, dual_sqrt(dual_add_scalar(disc, 1e-20))), 0.5);
    return dual_sqrt(dual_add_scalar(r2, 1e-12));
}

void metric_ginv(Dual q[4], out Dual g[10]) {
    float a = bh_a;
    Dual r = kerr_r(q[1], q[2], q[3], a);
    Dual r2 = dual_mul(r, r);
    Dual ra2 = dual_add_scalar(r2, a * a);
    Dual H = dual_div(dual_mul_scalar(dual_mul(r2, r), 2.0 * bh_M),
                      dual_add(dual_mul(r2, r2), dual_mul_scalar(dual_mul(q[3], q[3]), a * a)));
    Dual l1 = dual_div(dual_add(dual_mul(r, q[1]), dual_mul_scalar(q[2], a)), ra2);
    Dual l2 = dual_div(dual_sub(dual_mul(r, q[2]), dual_mul_scalar(q[1], a)), ra2);
    Dual l3 = dual_div(q[3], r);
    g[0] = dual_scalar_sub(-1.0, H);
    g[1] = dual_mul(H, l1);
    g[2] = dual_mul(H, l2);
    g[3] = dual_mul(H, l3);
    g[4] = dual_scalar_sub(1.0, dual_mul(H, dual_mul(l1, l1)));
    g[5] = dual_neg(dual_mul(H, dual_mul(l1, l2)));
    g[6] = dual_neg(dual_mul(H, dual_mul(l1, l3)));
    g[7] = dual_scalar_sub(1.0, dual_mul(H, dual_mul(l2, l2)));
    g[8] = dual_neg(dual_mul(H, dual_mul(l2, l3)));
    g[9] = dual_scalar_sub(1.0, dual_mul(H, dual_mul(l3, l3)));
}

float metric_horizon_radius() { return bh_M + sqrt(max(bh_M * bh_M - bh_a * bh_a, 0.0)); }
float metric_radius(vec3 x) { return kerr_r(dual_const(x.x), dual_const(x.y), dual_const(x.z), bh_a).f; }

#endif
