#ifndef TAO_GLSL
#define TAO_GLSL
// ---------------------------------------------------------------------------
// Tao's explicit symplectic integrator for non-separable Hamiltonians,
// written from M. Tao, Phys. Rev. E 94, 043303 (2016), in that paper's notation.
// Needs geodesic.glsl.
//
// H(q, p) = 1/2 g^{mu nu}(q) p_mu p_nu mixes q and p, so leapfrog doesn't apply.
// Tao adds a copy (x, y) of phase space and integrates
//     Hbar = H_A + H_B + omega H_C,
//     H_A = H(q, y),   H_B = H(x, p),   H_C = 1/2 (|q - x|^2 + |p - y|^2).
// Each piece has an exact, explicit flow:
//     phi_A(d): p -= d dH/dq(q, y),   x += d dH/dp(q, y)
//     phi_B(d): q += d dH/dp(x, p),   y -= d dH/dq(x, p)
//     phi_C(d): rotates (q - x, p - y) by the angle 2 omega d; q + x, p + y are fixed
// and the 2nd-order step is phi_A(h/2) phi_B(h/2) phi_C(h) phi_B(h/2) phi_A(h/2).
// (q, p) is the solution; (x, y) stays close to it when omega h is small.
// The approach for geodesics of arbitrary metrics with autodiff follows FANTASY:
// P. Christian & C.-k. Chan, ApJ 909, 67 (2021), arXiv:2010.02237.
//
// Strength: a fixed step and no secular drift. The constraint H = 0 and the
// conserved energy/angular momentum of a stationary metric (Kerr, Schwarzschild)
// oscillate but don't wander off, even after many orbits near a photon sphere.
// Weakness: the step is fixed (no error control), and it is not for metrics
// whose shift exceeds light speed: with a superluminal warp bubble the two
// copies decouple. Use rk45.glsl there.
//
// Choosing omega: Tao asks for omega h << 1 but omega large enough to hold the
// copies together; around a mass M = 1, h = 0.01-0.05 with omega = 10 gave a
// 7-20x smaller energy error than omega = 1 for a Schwarzschild ray. Watch for
// resonances: some (h, omega, metric) combinations blow up, so test yours.
// Varying h between steps breaks the symplectic property; doing it only far
// from the mass (where nothing much happens) is a fine compromise.
//
//     TaoState s = tao_init(q, p);
//     for (...) { vec4 q0 = s.q; tao_step4(s, h, 10.0); /* test q0 -> s.q */ }
// ---------------------------------------------------------------------------

struct TaoState { vec4 q, p, x, y; };

TaoState tao_init(vec4 q, vec4 p) { return TaoState(q, p, q, p); }

void tao_flow_a(inout TaoState s, float d) {
    vec4 dHdp, minus_dHdq;
    hamilton_rhs(s.q, s.y, dHdp, minus_dHdq);
    s.p += d * minus_dHdq;
    s.x += d * dHdp;
}

void tao_flow_b(inout TaoState s, float d) {
    vec4 dHdp, minus_dHdq;
    hamilton_rhs(s.x, s.p, dHdp, minus_dHdq);
    s.q += d * dHdp;
    s.y += d * minus_dHdq;
}

void tao_flow_c(inout TaoState s, float d, float omega) {
    float c = cos(2.0 * omega * d), sn = sin(2.0 * omega * d);
    vec4 mq = 0.5 * (s.q + s.x), mp = 0.5 * (s.p + s.y);   // fixed by this flow
    vec4 dq = 0.5 * (s.q - s.x), dp = 0.5 * (s.p - s.y);   // rotated
    vec4 rq = c * dq + sn * dp, rp = c * dp - sn * dq;
    s.q = mq + rq;  s.x = mq - rq;
    s.p = mp + rp;  s.y = mp - rp;
}

// second order: symmetric composition
void tao_step2(inout TaoState s, float h, float omega) {
    tao_flow_a(s, 0.5 * h);
    tao_flow_b(s, 0.5 * h);
    tao_flow_c(s, h, omega);
    tao_flow_b(s, 0.5 * h);
    tao_flow_a(s, 0.5 * h);
}

// fourth order: the triple jump (Tao's eq. for order l + 2 from order l, l = 2):
// steps g1 h, g0 h, g1 h with g1 = 1 / (2 - 2^(1/3)), g0 = 1 - 2 g1
void tao_step4(inout TaoState s, float h, float omega) {
    float g1 = 1.0 / (2.0 - pow(2.0, 1.0 / 3.0));
    float g0 = 1.0 - 2.0 * g1;
    tao_step2(s, g1 * h, omega);
    tao_step2(s, g0 * h, omega);
    tao_step2(s, g1 * h, omega);
}

// Rescale both copies' momenta by the same factor (see renormalise() in
// geodesic.glsl). Needed where light blueshifts without bound, e.g. a ray traced
// backwards toward a horizon. H_C isn't scale-free, so rescaling slightly
// perturbs the scheme; do it only when |p| has grown a lot.
void tao_rescale(inout TaoState s, inout float log_scale) {
    float k = length(s.p.yzw);
    s.p /= k;
    s.y /= k;
    log_scale += log(k);
}

#endif
