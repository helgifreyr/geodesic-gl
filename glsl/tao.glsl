#ifndef TAO_GLSL
#define TAO_GLSL
// LICENSING NOTE: this file is derived from FANTASY (GPL-3.0,
// https://github.com/pierrechristian/FANTASY), so its MIT license is being
// sorted out with the authors. See "License" in README.md.
// ---------------------------------------------------------------------------
// Tao's explicit symplectic integrator for non-separable Hamiltonians
// (M. Tao, Phys. Rev. E 94, 043303 (2016)), applied to geodesics of arbitrary
// metrics as in FANTASY (P. Christian & C.-k. Chan, ApJ 909, 67 (2021),
// arXiv:2010.02237). Needs geodesic.glsl.
//
// H = 1/2 g^{mu nu}(q) p_mu p_nu mixes q and p, so ordinary leapfrog doesn't
// apply. Tao doubles phase space to (q1, p1, q2, p2) with
//     H~ = H(q1, p2) + H(q2, p1) + omega/2 (|q1 - q2|^2 + |p1 - p2|^2)
// and splits it into three exactly solvable flows. The two copies stay together
// when the step is small next to 1/omega.
//
// Strength: a fixed step and no secular drift. The constraint H = 0 and the
// conserved energy/angular momentum of a stationary metric (Kerr, Schwarzschild)
// oscillate but don't wander off, even after many orbits near a photon sphere.
// Weakness: the step is fixed (no error control), and it is not for metrics
// whose shift exceeds light speed: with a superluminal warp bubble the two
// copies decouple. Use rk45.glsl there.
//
// omega couples the copies. Tao asks for omega h << 1 but omega large enough to
// hold the copies together; around a mass M = 1, h = 0.01-0.05 with omega = 10
// gave a 7-20x smaller energy error than omega = 1 for a Schwarzschild ray. Watch for
// resonances: some (h, omega, metric) combinations blow up, so test yours.
// Varying h between steps breaks the symplectic property; doing it only far
// from the mass (where nothing much happens) is a fine compromise.
//
//     TaoState s = tao_init(q, p);
//     for (...) { vec4 q0 = s.q1; tao_step4(s, h, 10.0); /* test q0 -> s.q1 */ }
// ---------------------------------------------------------------------------

struct TaoState { vec4 q1, p1, q2, p2; };

TaoState tao_init(vec4 q, vec4 p) { return TaoState(q, p, q, p); }

// the flows of H(q1, p2) and of H(q2, p1)
void tao_phi_a(inout TaoState s, float d) {
    vec4 dq, dp; hamilton_rhs(s.q1, s.p2, dq, dp);
    s.p1 += d * dp;
    s.q2 += d * dq;
}
void tao_phi_b(inout TaoState s, float d) {
    vec4 dq, dp; hamilton_rhs(s.q2, s.p1, dq, dp);
    s.p2 += d * dp;
    s.q1 += d * dq;
}
// the coupling flow: rotates the difference between the copies by 2 omega d
void tao_phi_c(inout TaoState s, float d, float omega) {
    float c = cos(2.0 * omega * d), sn = sin(2.0 * omega * d);
    vec4 qs = s.q1 + s.q2, qd = s.q1 - s.q2, ps = s.p1 + s.p2, pd = s.p1 - s.p2;
    s.q1 = 0.5 * (qs + qd * c + pd * sn);
    s.p1 = 0.5 * (ps + pd * c - qd * sn);
    s.q2 = 0.5 * (qs - qd * c - pd * sn);
    s.p2 = 0.5 * (ps - pd * c + qd * sn);
}

// second order (symmetric Strang splitting)
void tao_step2(inout TaoState s, float h, float omega) {
    tao_phi_a(s, 0.5 * h);
    tao_phi_b(s, 0.5 * h);
    tao_phi_c(s, h, omega);
    tao_phi_b(s, 0.5 * h);
    tao_phi_a(s, 0.5 * h);
}

// Rescale both copies' momenta by the same factor (see renormalise() in
// geodesic.glsl). Needed where light blueshifts without bound, e.g. a ray traced
// backwards toward a horizon. The coupling term isn't scale-free, so rescaling
// slightly perturbs the scheme; do it only when |p| has grown a lot.
void tao_rescale(inout TaoState s, inout float log_scale) {
    float k = length(s.p1.yzw);
    s.p1 /= k; s.p2 /= k;
    log_scale += log(k);
}

// fourth order (Yoshida's triple jump over tao_step2)
void tao_step4(inout TaoState s, float h, float omega) {
    const float z1 = 1.3512071919596578;    // 1 / (2 - 2^(1/3))
    const float z0 = -1.7024143839193155;   // -2^(1/3) / (2 - 2^(1/3))
    tao_step2(s, z1 * h, omega);
    tao_step2(s, z0 * h, omega);
    tao_step2(s, z1 * h, omega);
}

#endif
