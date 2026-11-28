#include "geodesic.h"
#include <string.h>

static double quad(const Dual g[10], const double p[4], int deriv) {
#define G(i) (deriv ? g[i].s : g[i].f)
    return G(0)*p[0]*p[0] + G(4)*p[1]*p[1] + G(7)*p[2]*p[2] + G(9)*p[3]*p[3]
         + 2.0 * (G(1)*p[0]*p[1] + G(2)*p[0]*p[2] + G(3)*p[0]*p[3]
                + G(5)*p[1]*p[2] + G(6)*p[1]*p[3] + G(8)*p[2]*p[3]);
#undef G
}

static void raise(const Dual g[10], const double p[4], double k[4]) {
    k[0] = g[0].f*p[0] + g[1].f*p[1] + g[2].f*p[2] + g[3].f*p[3];
    k[1] = g[1].f*p[0] + g[4].f*p[1] + g[5].f*p[2] + g[6].f*p[3];
    k[2] = g[2].f*p[0] + g[5].f*p[1] + g[7].f*p[2] + g[8].f*p[3];
    k[3] = g[3].f*p[0] + g[6].f*p[1] + g[8].f*p[2] + g[9].f*p[3];
}

void geo_ginv_at(const GeoMetric* m, const double q[4], Dual g[10]) {
    Dual d[4];
    for (int i = 0; i < 4; i++) d[i] = dual_constant(q[i]);
    m->ginv(d, m->params, g);
}

double geo_hamiltonian(const GeoMetric* m, const double q[4], const double p[4]) {
    Dual g[10]; geo_ginv_at(m, q, g);
    return 0.5 * quad(g, p, 0);
}

void geo_velocity(const GeoMetric* m, const double q[4], const double p[4], double k[4]) {
    Dual g[10]; geo_ginv_at(m, q, g);
    raise(g, p, k);
}

void geo_rhs(const GeoMetric* m, const double q[4], const double p[4], double dq[4], double dp[4]) {
    Dual d[4], g[10];
    for (int w = 0; w < 4; w++) {
        for (int i = 0; i < 4; i++) d[i] = dual_create(q[i], i == w ? 1.0 : 0.0);
        m->ginv(d, m->params, g);
        dp[w] = -0.5 * quad(g, p, 1);
        if (w == 0) raise(g, p, dq);
    }
}

static void inv3(const double a[9], double o[9]) {
    double c0 = a[4]*a[8] - a[5]*a[7], c1 = a[5]*a[6] - a[3]*a[8], c2 = a[3]*a[7] - a[4]*a[6];
    double det = a[0]*c0 + a[1]*c1 + a[2]*c2;
    o[0] = c0 / det; o[1] = (a[2]*a[7] - a[1]*a[8]) / det; o[2] = (a[1]*a[5] - a[2]*a[4]) / det;
    o[3] = c1 / det; o[4] = (a[0]*a[8] - a[2]*a[6]) / det; o[5] = (a[2]*a[3] - a[0]*a[5]) / det;
    o[6] = c2 / det; o[7] = (a[1]*a[6] - a[0]*a[7]) / det; o[8] = (a[0]*a[4] - a[1]*a[3]) / det;
}

void geo_eulerian_momentum(const GeoMetric* m, const double q[4], const double dir[3], double p[4]) {
    Dual g[10]; geo_ginv_at(m, q, g);
    double a2 = -1.0 / g[0].f, alpha = sqrt(a2);
    double beta[3] = { a2 * g[1].f, a2 * g[2].f, a2 * g[3].f };
    double gup[9] = { g[4].f, g[5].f, g[6].f, g[5].f, g[7].f, g[8].f, g[6].f, g[8].f, g[9].f }, gdn[9];
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) gup[3*i + j] += beta[i] * beta[j] / a2;
    inv3(gup, gdn);
    double n2 = 0, el[3];
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) n2 += dir[i] * gdn[3*i + j] * dir[j];
    double s = 1.0 / sqrt(n2 > 1e-24 ? n2 : 1e-24);
    for (int i = 0; i < 3; i++) el[i] = s * (gdn[3*i] * dir[0] + gdn[3*i + 1] * dir[1] + gdn[3*i + 2] * dir[2]);
    p[0] = alpha + beta[0] * el[0] + beta[1] * el[1] + beta[2] * el[2];
    p[1] = el[0]; p[2] = el[1]; p[3] = el[2];
}

void geo_renormalise(double p[4], double* log_scale) {
    double s = sqrt(p[1]*p[1] + p[2]*p[2] + p[3]*p[3]);
    for (int i = 0; i < 4; i++) p[i] /= s;
    *log_scale += log(s);
}

// ---- Dormand-Prince 5(4) -------------------------------------------------------------
static const double A[7][6] = {
    { 0 },
    { 1.0/5 },
    { 3.0/40, 9.0/40 },
    { 44.0/45, -56.0/15, 32.0/9 },
    { 19372.0/6561, -25360.0/2187, 64448.0/6561, -212.0/729 },
    { 9017.0/3168, -355.0/33, 46732.0/5247, 49.0/176, -5103.0/18656 },
    { 35.0/384, 0, 500.0/1113, 125.0/192, -2187.0/6784, 11.0/84 },
};
static const double E[7] = { 71.0/57600, 0, -71.0/16695, 71.0/1920, -17253.0/339200, 22.0/525, -1.0/40 };

double geo_rk45_try(const GeoMetric* m, const double q[4], const double p[4], double h, double tol,
                    double nq[4], double np[4]) {
    double kq[7][4], kp[7][4], tq[4], tp[4];
    geo_rhs(m, q, p, kq[0], kp[0]);
    for (int s = 1; s < 7; s++) {
        for (int i = 0; i < 4; i++) {
            double aq = 0, ap = 0;
            for (int j = 0; j < s; j++) { aq += A[s][j] * kq[j][i]; ap += A[s][j] * kp[j][i]; }
            tq[i] = q[i] + h * aq; tp[i] = p[i] + h * ap;
        }
        geo_rhs(m, tq, tp, kq[s], kp[s]);
    }
    memcpy(nq, tq, sizeof tq); memcpy(np, tp, sizeof tp);   // stage 7 is the 5th-order solution (FSAL)
    double err = 0;
    for (int i = 0; i < 4; i++) {
        double eq = 0, ep = 0;
        for (int j = 0; j < 7; j++) { eq += E[j] * kq[j][i]; ep += E[j] * kp[j][i]; }
        eq = fabs(h * eq) / (tol * (1 + fabs(q[i])));
        ep = fabs(h * ep) / (tol * (1 + fabs(p[i])));
        if (eq > err) err = eq;
        if (ep > err) err = ep;
    }
    return err;
}

double geo_rk45_next_h(double h, double err) {
    double f = 0.9 * pow(err > 1e-10 ? err : 1e-10, -0.2);
    return h * (f < 0.2 ? 0.2 : f > 4.0 ? 4.0 : f);
}

double geo_rk45_step(const GeoMetric* m, double q[4], double p[4], double* h, double tol) {
    for (;;) {
        double nq[4], np[4], used = *h;
        double err = geo_rk45_try(m, q, p, used, tol, nq, np);
        *h = geo_rk45_next_h(used, err);
        if (err <= 1.0) { memcpy(q, nq, sizeof nq); memcpy(p, np, sizeof np); return used; }
    }
}

// ---- Tao (Phys. Rev. E 94, 043303 (2016)), same notation as glsl/tao.glsl -----------------
void geo_tao_init(GeoTao* s, const double q[4], const double p[4]) {
    for (int i = 0; i < 4; i++) { s->q[i] = s->x[i] = q[i]; s->p[i] = s->y[i] = p[i]; }
}
static void flow_a(const GeoMetric* m, GeoTao* s, double d) {      // H_A = H(q, y)
    double dHdp[4], mdHdq[4];
    geo_rhs(m, s->q, s->y, dHdp, mdHdq);
    for (int i = 0; i < 4; i++) { s->p[i] += d * mdHdq[i]; s->x[i] += d * dHdp[i]; }
}
static void flow_b(const GeoMetric* m, GeoTao* s, double d) {      // H_B = H(x, p)
    double dHdp[4], mdHdq[4];
    geo_rhs(m, s->x, s->p, dHdp, mdHdq);
    for (int i = 0; i < 4; i++) { s->q[i] += d * dHdp[i]; s->y[i] += d * mdHdq[i]; }
}
static void flow_c(GeoTao* s, double d, double omega) {            // omega H_C: a rotation
    double c = cos(2 * omega * d), sn = sin(2 * omega * d);
    for (int i = 0; i < 4; i++) {
        double mq = 0.5 * (s->q[i] + s->x[i]), mp = 0.5 * (s->p[i] + s->y[i]);
        double dq = 0.5 * (s->q[i] - s->x[i]), dp = 0.5 * (s->p[i] - s->y[i]);
        double rq = c * dq + sn * dp, rp = c * dp - sn * dq;
        s->q[i] = mq + rq; s->x[i] = mq - rq;
        s->p[i] = mp + rp; s->y[i] = mp - rp;
    }
}
void geo_tao_step2(const GeoMetric* m, GeoTao* s, double h, double omega) {
    flow_a(m, s, 0.5 * h);
    flow_b(m, s, 0.5 * h);
    flow_c(s, h, omega);
    flow_b(m, s, 0.5 * h);
    flow_a(m, s, 0.5 * h);
}
void geo_tao_step4(const GeoMetric* m, GeoTao* s, double h, double omega) {
    double g1 = 1.0 / (2.0 - cbrt(2.0)), g0 = 1.0 - 2.0 * g1;      // triple jump
    geo_tao_step2(m, s, g1 * h, omega);
    geo_tao_step2(m, s, g0 * h, omega);
    geo_tao_step2(m, s, g1 * h, omega);
}
void geo_tao_rescale(GeoTao* s, double* log_scale) {
    double k = sqrt(s->p[1]*s->p[1] + s->p[2]*s->p[2] + s->p[3]*s->p[3]);
    for (int i = 0; i < 4; i++) { s->p[i] /= k; s->y[i] /= k; }
    *log_scale += log(k);
}
