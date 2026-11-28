#ifndef METRIC_ALCUBIERRE_GLSL
#define METRIC_ALCUBIERRE_GLSL
// ---------------------------------------------------------------------------
// Alcubierre warp bubble (M. Alcubierre, Class. Quantum Grav. 11 (1994) L73)
// moving along +x at constant speed v (any v, including v > 1), centred on the
// origin at t = 0, with an optional Van Den Broeck pocket inside
// (C. Van Den Broeck, Class. Quantum Grav. 16 (1999) 3973):
//
//   ds^2 = -dt^2 + B^2(r_s) [ (dx - v f(r_s) dt)^2 + dy^2 + dz^2 ]
//   r_s = |(x - v t, y, z)|
//   f(r) = [tanh(sigma (r + R)) - tanh(sigma (r - R))] / (2 tanh(sigma R))
//   B(r) = 1 + alpha for r < Rt, his eq. 12 across Rt..Rt + Dt, 1 beyond:
//          B = alpha (-(n-1) w^n + n w^(n-1)) + 1,  w = (Rt + Dt - r) / Dt
//
// With alpha = 0 (or B = 1) this is plain Alcubierre. Lapse 1, shift
// beta^x = -v f, spatial metric B^2 delta, so the inverse is
//   g^00 = -1,  g^0x = -v f,  g^xx = 1/B^2 - v^2 f^2,  g^yy = g^zz = 1/B^2.
//
// A time-dependent metric: the bubble moves, so dH/dt != 0 and photon energy is
// not conserved. Inside a superluminal bubble use rk45.glsl, not tao.glsl.
// The pocket wall is very thin and steep (n = 80): cap the step near it, see
// examples in README.
// ---------------------------------------------------------------------------
uniform float alc_v;        // bubble speed (c = 1)
uniform float alc_R;        // bubble radius
uniform float alc_sigma;    // wall sharpness (wall thickness ~ 1/sigma)
uniform float vdb_alpha;    // pocket: inside is 1 + alpha times bigger (0 = no pocket)
uniform float vdb_R, vdb_D; // pocket: inner radius Rt and wall thickness Dt (needs Rt + Dt < R)
uniform float vdb_n;        // pocket: steepness n (Van Den Broeck uses 80)

Dual alc_shape(Dual r) {
    float n = 2.0 * tanh(alc_sigma * alc_R);
    Dual a = dual_tanh(dual_mul_scalar(dual_add_scalar(r,  alc_R), alc_sigma));
    Dual b = dual_tanh(dual_mul_scalar(dual_add_scalar(r, -alc_R), alc_sigma));
    return dual_div_scalar(dual_sub(a, b), n);
}

Dual vdb_B(Dual r) {
    if (vdb_alpha == 0.0 || r.f >= vdb_R + vdb_D) return dual_const(1.0);
    if (r.f <= vdb_R) return dual_const(1.0 + vdb_alpha);
    Dual w = dual_div_scalar(dual_scalar_sub(vdb_R + vdb_D, r), vdb_D);
    Dual wn1 = dual_pow(w, vdb_n - 1.0);
    return dual_add_scalar(dual_mul_scalar(dual_mul(wn1, dual_scalar_sub(vdb_n, dual_mul_scalar(w, vdb_n - 1.0))), vdb_alpha), 1.0);
}

// position relative to the bubble centre at the event q
vec3 alc_comoving(vec4 q) { return vec3(q.y - alc_v * q.x, q.z, q.w); }

void metric_ginv(Dual q[4], out Dual g[10]) {
    Dual xs = dual_sub(q[1], dual_mul_scalar(q[0], alc_v));
    Dual r2 = dual_add(dual_add(dual_mul(xs, xs), dual_mul(q[2], q[2])), dual_mul(q[3], q[3]));
    Dual r  = dual_sqrt(dual_add_scalar(r2, 1e-12));
    Dual vf = dual_mul_scalar(alc_shape(r), alc_v);
    Dual B  = vdb_B(r);
    Dual iB2 = dual_scalar_div(1.0, dual_mul(B, B));
    Dual Z = dual_const(0.0);
    g[0] = dual_const(-1.0); g[1] = dual_neg(vf); g[2] = Z; g[3] = Z;
    g[4] = dual_sub(iB2, dual_mul(vf, vf)); g[5] = Z; g[6] = Z;
    g[7] = iB2; g[8] = Z; g[9] = iB2;
}

// beyond this comoving radius the metric is flat to ~1e-5
float metric_influence_radius() { return alc_R + 6.0 / alc_sigma; }

#endif
