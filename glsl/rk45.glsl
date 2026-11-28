#ifndef RK45_GLSL
#define RK45_GLSL
// ---------------------------------------------------------------------------
// Dormand-Prince 5(4) with adaptive step size. Needs geodesic.glsl.
//
// The general-purpose choice: copes with time-dependent metrics, sharp features
// and superluminal shifts (warp drives), and picks its own step. Typical use:
//
//     float h = 0.05;
//     for (...) {
//         vec4 nq, np;
//         float err = rk45_try(q, p, h, tol, nq, np);
//         if (err <= 1.0) { /* accept: test q -> nq for hits */ q = nq; p = np; renormalise(p, logs); }
//         h = rk45_next_h(h, err);
//     }
//
// Not symplectic: over very long paths (many orbits near a photon sphere) the
// constraint H = 0 drifts slowly. tao.glsl is the alternative there.
// ---------------------------------------------------------------------------

// One trial step. Returns the error ratio: <= 1 means accept nq, np.
float rk45_try(vec4 q, vec4 p, float h, float tol, out vec4 nq, out vec4 np) {
    vec4 k1q,k1p,k2q,k2p,k3q,k3p,k4q,k4p,k5q,k5p,k6q,k6p,k7q,k7p;
    hamilton_rhs(q, p, k1q, k1p);
    hamilton_rhs(q + h*(0.2*k1q), p + h*(0.2*k1p), k2q, k2p);
    hamilton_rhs(q + h*(3.0/40.0*k1q + 9.0/40.0*k2q),
                 p + h*(3.0/40.0*k1p + 9.0/40.0*k2p), k3q, k3p);
    hamilton_rhs(q + h*(44.0/45.0*k1q - 56.0/15.0*k2q + 32.0/9.0*k3q),
                 p + h*(44.0/45.0*k1p - 56.0/15.0*k2p + 32.0/9.0*k3p), k4q, k4p);
    hamilton_rhs(q + h*(19372.0/6561.0*k1q - 25360.0/2187.0*k2q + 64448.0/6561.0*k3q - 212.0/729.0*k4q),
                 p + h*(19372.0/6561.0*k1p - 25360.0/2187.0*k2p + 64448.0/6561.0*k3p - 212.0/729.0*k4p), k5q, k5p);
    hamilton_rhs(q + h*(9017.0/3168.0*k1q - 355.0/33.0*k2q + 46732.0/5247.0*k3q + 49.0/176.0*k4q - 5103.0/18656.0*k5q),
                 p + h*(9017.0/3168.0*k1p - 355.0/33.0*k2p + 46732.0/5247.0*k3p + 49.0/176.0*k4p - 5103.0/18656.0*k5p), k6q, k6p);
    nq = q + h*(35.0/384.0*k1q + 500.0/1113.0*k3q + 125.0/192.0*k4q - 2187.0/6784.0*k5q + 11.0/84.0*k6q);
    np = p + h*(35.0/384.0*k1p + 500.0/1113.0*k3p + 125.0/192.0*k4p - 2187.0/6784.0*k5p + 11.0/84.0*k6p);
    hamilton_rhs(nq, np, k7q, k7p);
    vec4 eq = h*(71.0/57600.0*k1q - 71.0/16695.0*k3q + 71.0/1920.0*k4q - 17253.0/339200.0*k5q + 22.0/525.0*k6q - 1.0/40.0*k7q);
    vec4 ep = h*(71.0/57600.0*k1p - 71.0/16695.0*k3p + 71.0/1920.0*k4p - 17253.0/339200.0*k5p + 22.0/525.0*k6p - 1.0/40.0*k7p);
    vec4 r1 = abs(eq) / (tol * (1.0 + abs(q)));
    vec4 r2 = abs(ep) / (tol * (1.0 + abs(p)));
    return max(max(max(r1.x, r1.y), max(r1.z, r1.w)), max(max(r2.x, r2.y), max(r2.z, r2.w)));
}

// next step size from this one's error ratio (grows at most 4x, shrinks at most 5x)
float rk45_next_h(float h, float err) {
    return h * clamp(0.9 * pow(max(err, 1e-10), -0.2), 0.2, 4.0);
}

#endif
