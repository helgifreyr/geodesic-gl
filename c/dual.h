// LICENSING NOTE: this file is derived from FANTASY (GPL-3.0,
// https://github.com/pierrechristian/FANTASY), so its MIT license is being
// sorted out with the authors. See "License" in README.md.
#ifndef GEODESIC_GL_DUAL_H
#define GEODESIC_GL_DUAL_H
// Forward-mode dual numbers (value f, derivative s) in double precision.
// Mirror of glsl/dual.glsl; the GLSL names dual_const / dual_var are aliases here.

#include <math.h>

typedef struct {
    double f;
    double s;
} Dual;

Dual dual_create(double first, double second);
Dual dual_constant(double value);
Dual dual_variable(double value);

Dual dual_add(Dual a, Dual b);
Dual dual_add_scalar(Dual a, double b);
Dual dual_sub(Dual a, Dual b);
Dual dual_sub_scalar(Dual a, double b);
Dual dual_scalar_sub(double a, Dual b);
Dual dual_mul(Dual a, Dual b);
Dual dual_mul_scalar(Dual a, double b);
Dual dual_div(Dual a, Dual b);
Dual dual_div_scalar(Dual a, double b);
Dual dual_scalar_div(double a, Dual b);
Dual dual_neg(Dual a);
Dual dual_pow(Dual a, double power);

Dual dual_sin(Dual a);
Dual dual_cos(Dual a);
Dual dual_tan(Dual a);
Dual dual_sqrt(Dual a);
Dual dual_exp(Dual a);
Dual dual_log(Dual a);
Dual dual_tanh(Dual a);

#define dual_const dual_constant
#define dual_var   dual_variable

#endif

