#ifndef GEODESIC_GL_DUAL_H
#define GEODESIC_GL_DUAL_H
// Dual numbers for forward-mode automatic differentiation, double precision.
// Header-only; the same functions as glsl/dual.glsl (see there for the rules).
// .f is the value, .s the derivative with respect to the seeded input.
#include <math.h>

typedef struct { double f, s; } Dual;

static inline Dual dual_create(double f, double s) { Dual d = { f, s }; return d; }
static inline Dual dual_constant(double a) { return dual_create(a, 0.0); }
static inline Dual dual_variable(double a) { return dual_create(a, 1.0); }
#define dual_const dual_constant
#define dual_var   dual_variable

static inline Dual dual_add(Dual u, Dual v)          { return dual_create(u.f + v.f, u.s + v.s); }
static inline Dual dual_sub(Dual u, Dual v)          { return dual_create(u.f - v.f, u.s - v.s); }
static inline Dual dual_neg(Dual u)                  { return dual_create(-u.f, -u.s); }
static inline Dual dual_add_scalar(Dual u, double c) { return dual_create(u.f + c, u.s); }
static inline Dual dual_sub_scalar(Dual u, double c) { return dual_create(u.f - c, u.s); }
static inline Dual dual_scalar_sub(double c, Dual u) { return dual_create(c - u.f, -u.s); }

static inline Dual dual_mul(Dual u, Dual v)          { return dual_create(u.f * v.f, u.s * v.f + u.f * v.s); }
static inline Dual dual_mul_scalar(Dual u, double c) { return dual_create(u.f * c, u.s * c); }
static inline Dual dual_div(Dual u, Dual v) {
    double q = u.f / v.f;
    return dual_create(q, (u.s - q * v.s) / v.f);
}
static inline Dual dual_div_scalar(Dual u, double c) { return dual_create(u.f / c, u.s / c); }
static inline Dual dual_scalar_div(double c, Dual u) {
    double q = c / u.f;
    return dual_create(q, -q * u.s / u.f);
}

static inline Dual dual_pow(Dual u, double n) {
    double un1 = pow(u.f, n - 1.0);
    return dual_create(un1 * u.f, n * un1 * u.s);
}
static inline Dual dual_sqrt(Dual u) { double r = sqrt(u.f); return dual_create(r, 0.5 * u.s / r); }
static inline Dual dual_exp(Dual u)  { double e = exp(u.f);  return dual_create(e, e * u.s); }
static inline Dual dual_log(Dual u)  { return dual_create(log(u.f), u.s / u.f); }
static inline Dual dual_sin(Dual u)  { return dual_create(sin(u.f), cos(u.f) * u.s); }
static inline Dual dual_cos(Dual u)  { return dual_create(cos(u.f), -sin(u.f) * u.s); }
static inline Dual dual_tan(Dual u)  { double t = tan(u.f);  return dual_create(t, (1.0 + t * t) * u.s); }
static inline Dual dual_tanh(Dual u) { double t = tanh(u.f); return dual_create(t, (1.0 - t * t) * u.s); }

#endif
