#ifndef DUAL_GLSL
#define DUAL_GLSL
// ---------------------------------------------------------------------------
// Dual numbers for forward-mode automatic differentiation.
//
// A dual number is a + b e with e^2 = 0. Evaluating a function at x + 1 e gives
// f(x) + f'(x) e, so carrying (value, derivative) pairs through ordinary
// arithmetic yields exact derivatives (to float rounding) with no step size.
// Here .f is the value and .s the derivative ("slope") with respect to whichever
// input was seeded with s = 1.
//
// Rules used below, for u = (u, u') and v = (v, v'):
//   u + v = (u + v, u' + v')         u v = (u v, u' v + u v')
//   u / v = (u / v, (u' - (u/v) v') / v)
//   g(u)  = (g(u), g'(u) u')          (chain rule, for each elementary g)
// ---------------------------------------------------------------------------

struct Dual { float f; float s; };

Dual dual_const(float a) { return Dual(a, 0.0); }   // a constant: slope 0
Dual dual_var(float a)   { return Dual(a, 1.0); }   // the variable we differentiate by

// sums and differences
Dual dual_add(Dual u, Dual v)        { return Dual(u.f + v.f, u.s + v.s); }
Dual dual_sub(Dual u, Dual v)        { return Dual(u.f - v.f, u.s - v.s); }
Dual dual_neg(Dual u)                { return Dual(-u.f, -u.s); }
Dual dual_add_scalar(Dual u, float c) { return Dual(u.f + c, u.s); }
Dual dual_sub_scalar(Dual u, float c) { return Dual(u.f - c, u.s); }
Dual dual_scalar_sub(float c, Dual u) { return Dual(c - u.f, -u.s); }

// products and quotients
Dual dual_mul(Dual u, Dual v)        { return Dual(u.f * v.f, u.s * v.f + u.f * v.s); }
Dual dual_mul_scalar(Dual u, float c) { return Dual(u.f * c, u.s * c); }
Dual dual_div(Dual u, Dual v) {
    float q = u.f / v.f;
    return Dual(q, (u.s - q * v.s) / v.f);
}
Dual dual_div_scalar(Dual u, float c) { return Dual(u.f / c, u.s / c); }
Dual dual_scalar_div(float c, Dual u) {             // c / u, slope -c u' / u^2
    float q = c / u.f;
    return Dual(q, -q * u.s / u.f);
}

// elementary functions: (g(u), g'(u) u')
Dual dual_pow(Dual u, float n) {                    // u^n for a constant exponent n
    float un1 = pow(u.f, n - 1.0);
    return Dual(un1 * u.f, n * un1 * u.s);
}
Dual dual_sqrt(Dual u) {
    float r = sqrt(u.f);
    return Dual(r, 0.5 * u.s / r);
}
Dual dual_exp(Dual u) {
    float e = exp(u.f);
    return Dual(e, e * u.s);
}
Dual dual_log(Dual u) { return Dual(log(u.f), u.s / u.f); }
Dual dual_sin(Dual u) { return Dual(sin(u.f), cos(u.f) * u.s); }
Dual dual_cos(Dual u) { return Dual(cos(u.f), -sin(u.f) * u.s); }
Dual dual_tan(Dual u) {
    float t = tan(u.f);
    return Dual(t, (1.0 + t * t) * u.s);
}
Dual dual_tanh(Dual u) {
    float t = tanh(clamp(u.f, -15.0, 15.0));        // clamp: some drivers return NaN for large |x|
    return Dual(t, (1.0 - t * t) * u.s);
}

#endif
