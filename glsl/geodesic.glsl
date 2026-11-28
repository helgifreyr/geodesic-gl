#ifndef GEODESIC_GLSL
#define GEODESIC_GLSL
// ---------------------------------------------------------------------------
// geodesic-gl: metric-agnostic light rays. Include after dual.glsl and after a
// metric file that defines
//
//     void metric_ginv(Dual q[4], out Dual g[10]);
//
// the inverse metric g^{mu nu} at the event q = (t, x, y, z), packed symmetric:
//     0:g00 1:g01 2:g02 3:g03 4:g11 5:g12 6:g13 7:g22 8:g23 9:g33
// written with Dual arithmetic. That is the only thing a metric has to provide.
//
// Light follows the Hamiltonian
//     H = 1/2 g^{mu nu}(q) p_mu p_nu = 0,   dq/dl = dH/dp,   dp/dl = -dH/dq.
// dH/dq comes from forward-mode autodiff: metric_ginv is evaluated once per
// coordinate (t, x, y, z) with that coordinate's derivative seeded to 1. Time is
// included, so metrics that change with time (a moving warp bubble) just work.
//
// The approach (geodesics from the Hamiltonian, metric derivatives by forward-mode
// automatic differentiation, Tao's symplectic integrator) follows FANTASY:
//   P. Christian & C.-k. Chan, ApJ 909, 67 (2021), arXiv:2010.02237.
//
// p is the covariant momentum (lower index). For light it can be rescaled freely
// (p -> c p gives the same ray), which renormalise() uses.
// ---------------------------------------------------------------------------

// g^{mu nu} p_mu p_nu, from the values (deriv = false) or the derivatives
float ginv_quad(Dual g[10], vec4 p, bool deriv) {
    #define G(i) (deriv ? g[i].s : g[i].f)
    return G(0)*p.x*p.x + G(4)*p.y*p.y + G(7)*p.z*p.z + G(9)*p.w*p.w
         + 2.0 * (G(1)*p.x*p.y + G(2)*p.x*p.z + G(3)*p.x*p.w
                + G(5)*p.y*p.z + G(6)*p.y*p.w + G(8)*p.z*p.w);
    #undef G
}

// g^{mu nu} p_nu
vec4 ginv_raise(Dual g[10], vec4 p) {
    return vec4(g[0].f*p.x + g[1].f*p.y + g[2].f*p.z + g[3].f*p.w,
                g[1].f*p.x + g[4].f*p.y + g[5].f*p.z + g[6].f*p.w,
                g[2].f*p.x + g[5].f*p.y + g[7].f*p.z + g[8].f*p.w,
                g[3].f*p.x + g[6].f*p.y + g[8].f*p.z + g[9].f*p.w);
}

// the metric at a plain (non-dual) event
void metric_ginv_at(vec4 q, out Dual g[10]) {
    Dual d[4];
    for (int i = 0; i < 4; i++) d[i] = dual_const(q[i]);
    metric_ginv(d, g);
}

// H itself. Zero for light; how far it drifts from zero measures integration error.
float hamiltonian(vec4 q, vec4 p) {
    Dual g[10]; metric_ginv_at(q, g);
    return 0.5 * ginv_quad(g, p, false);
}

// contravariant direction of travel k^mu = dq/dl = g^{mu nu} p_nu
vec4 geodesic_velocity(vec4 q, vec4 p) {
    Dual g[10]; metric_ginv_at(q, g);
    return ginv_raise(g, p);
}

// Hamilton's equations: dq = dH/dp, dp = -dH/dq
void hamilton_rhs(vec4 q, vec4 p, out vec4 dq, out vec4 dp) {
    Dual d[4]; Dual g[10];
    for (int w = 0; w < 4; w++) {
        for (int i = 0; i < 4; i++) d[i] = Dual(q[i], i == w ? 1.0 : 0.0);
        metric_ginv(d, g);
        dp[w] = -0.5 * ginv_quad(g, p, true);
        if (w == 0) dq = ginv_raise(g, p);
    }
}

// Camera rays. Past-directed null momentum seen by the Eulerian (normal)
// observer at q looking along the spatial coordinate direction dir. Works for any
// metric with a spacelike time slice, via the 3+1 split:
//   alpha^2 = -1/g^00,  beta^i = alpha^2 g^0i,  gamma^ij = g^ij + beta^i beta^j / alpha^2
//   k = -n + e  =>  p_mu = (alpha + beta_i e^i, gamma_ij e^j),  e normalised by gamma.
// The observer measures -p.u = 1, so later Doppler factors are relative to it:
// light that ends at an emitter with 4-velocity u_e has frequency ratio
//   observed / emitted = 1 / (-p.u_e)   (times exp(-log_scale) after renormalise).
// "dir" is in coordinate components; the 3+1 metric gamma decides the angles.
vec4 eulerian_null_momentum(vec4 q, vec3 dir) {
    Dual g[10]; metric_ginv_at(q, g);
    float a2 = -1.0 / g[0].f;
    float alpha = sqrt(a2);
    vec3 beta = a2 * vec3(g[1].f, g[2].f, g[3].f);
    mat3 gup = mat3(g[4].f, g[5].f, g[6].f,
                    g[5].f, g[7].f, g[8].f,
                    g[6].f, g[8].f, g[9].f) + outerProduct(beta, beta) / a2;
    mat3 gdn = inverse(gup);
    vec3 e = dir / sqrt(max(dot(dir, gdn * dir), 1e-12));
    vec3 e_low = gdn * e;
    return vec4(alpha + dot(beta, e_low), e_low);
}

// Light near a horizon can red- or blueshift by hundreds of e-folds, which
// overflows a float. Null rays don't care about the scale of p, so rescale
// every step and keep the log of the total. (Not for the Tao integrator,
// whose two copies must be scaled together: tao_rescale() in tao.glsl.)
void renormalise(inout vec4 p, inout float log_scale) {
    float s = length(p.yzw);
    p /= s;
    log_scale += log(s);
}

#endif
