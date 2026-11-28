// geodesic-gl checks, in double precision against things known independently.
// `make test`. Exit code 0 = all passed.
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "../c/geodesic.h"
#include "../c/metrics.h"

static int failures = 0;
static char buf[256];
static void check(const char* name, int ok, const char* detail) {
    printf("[%s] %-58s %s\n", ok ? " ok " : "FAIL", name, detail);
    if (!ok) failures++;
}

// largest relative |autodiff - central finite difference| of dH/dq over some events
static double ad_vs_fd(const GeoMetric* m, double ev[][4], int n) {
    const double pj[4] = { 1.1, 0.6, -0.4, 0.3 };
    double worst = 0;
    for (int k = 0; k < n; k++) {
        double dq[4], dp[4];
        geo_rhs(m, ev[k], pj, dq, dp);
        for (int w = 0; w < 4; w++) {
            double a[4], b[4], h = 1e-6;
            memcpy(a, ev[k], 32); memcpy(b, ev[k], 32); a[w] += h; b[w] -= h;
            double fd = (geo_hamiltonian(m, a, pj) - geo_hamiltonian(m, b, pj)) / (2 * h);
            worst = fmax(worst, fabs(-dp[w] - fd) / fmax(1, fabs(fd)));
        }
    }
    return worst;
}

// a ray in the equatorial plane z = 0 coming in from x = -X0 along +x with
// impact parameter b (y = b): photon energy E = 1, L_z = -b * p_x ... set up as a
// covariant momentum with p_t = -1 and the null condition solved for p_x.
static void incoming_ray(const GeoMetric* m, double X0, double b, double q[4], double p[4]) {
    q[0] = 0; q[1] = -X0; q[2] = b; q[3] = 0;
    // solve H(p_x) = 0 for p = (-1, p_x, 0, 0), the root with the ray moving toward +x
    Dual g[10]; geo_ginv_at(m, q, g);
    double A = g[4].f, B = 2 * g[1].f * -1, C = g[0].f;
    double px = (-B + sqrt(B * B - 4 * A * C)) / (2 * A);
    p[0] = -1; p[1] = px; p[2] = 0; p[3] = 0;
}

// follow a ray until it falls in (returns 1) or gets far away (0)
static int captured(const GeoMetric* m, double q[4], double p[4], double rh, int tao, double* maxdrift) {
    double h = 0.05;
    GeoTao s; geo_tao_init(&s, q, p);
    for (int n = 0; n < 200000; n++) {
        double* x = tao ? s.q1 : q;
        double rr = sqrt(x[1]*x[1] + x[2]*x[2] + x[3]*x[3]);
        if (rr < rh) return 1;
        if (rr > 200) return 0;
        if (tao) geo_tao_step4(m, &s, 0.02, 10.0);
        else geo_rk45_step(m, q, p, &h, 1e-10);
        if (maxdrift) *maxdrift = fmax(*maxdrift, fabs(tao ? geo_hamiltonian(m, s.q1, s.p1) : geo_hamiltonian(m, q, p)));
    }
    return -1;
}

int main(void) {
    printf("geodesic-gl checks\n\n");

    SchwarzschildParams sp = { 1.0 };
    GeoMetric schw = { metric_schwarzschild, &sp };
    KerrParams kp = { 1.0, 0.9 };
    GeoMetric kerr = { metric_kerr, &kp };
    AlcubierreParams ap = { 2.0, 2.2, 6.0, 0, 0, 0, 0 };
    GeoMetric alc = { metric_alcubierre, &ap };
    AlcubierreParams vp = { 0.0, 2.2, 6.0, 4.0, 0.85, 0.85, 80.0 };
    GeoMetric vdb = { metric_alcubierre, &vp };

    // 1. autodiff dH/dq against finite differences, every metric
    {
        double ev[4][4] = { {0, 6, 1, 0.5}, {3, -2.5, 1.2, 0.7}, {1, 0.2, -3, 2.0}, {-2, 1.1, 0.4, -1.6} };
        double ea[4][4] = { {0, 0.3, 0.2, 0.1}, {1, 2.1, 1.0, 0.4}, {1.5, 5.0, 0.8, 0.2}, {-1, -0.4, 2.2, 0.1} };
        double ev2[3][4] = { {0, 0.3, 0.2, 0.1}, {0, 1.0, 0.6, 0.4}, {0, 1.6, 0.4, 0.1} };   // VdB: inside, wall, outside
        double ws = ad_vs_fd(&schw, ev, 4), wk = ad_vs_fd(&kerr, ev, 4), wa = ad_vs_fd(&alc, ea, 4), wv = ad_vs_fd(&vdb, ev2, 3);
        snprintf(buf, sizeof buf, "Schw %.0e, Kerr %.0e, Alc %.0e, VdB %.0e", ws, wk, wa, wv);
        check("autodiff dH/dq matches finite differences", fmax(fmax(ws, wk), fmax(wa, wv)) < 1e-6, buf);
    }

    // 2. Kerr with a = 0 is Schwarzschild; Kerr's r solves the defining quartic
    {
        KerrParams k0 = { 1.0, 0.0 }; GeoMetric kz = { metric_kerr, &k0 };
        double q[4] = { 0, 3.1, -1.7, 2.2 }, worst = 0;
        Dual g1[10], g2[10]; geo_ginv_at(&kz, q, g1); geo_ginv_at(&schw, q, g2);
        for (int i = 0; i < 10; i++) worst = fmax(worst, fabs(g1[i].f - g2[i].f));
        double r = kerr_r(dual_constant(q[1]), dual_constant(q[2]), dual_constant(q[3]), kp.a).f;
        double rho2 = q[1]*q[1] + q[2]*q[2] + q[3]*q[3];
        double quartic = r*r*r*r - (rho2 - kp.a*kp.a) * r*r - kp.a*kp.a * q[3]*q[3];
        snprintf(buf, sizeof buf, "max |g(a=0) - g(Schw)| %.0e, quartic residual %.0e", worst, quartic);
        check("Kerr(a = 0) = Schwarzschild, r(x, y, z) correct", worst < 1e-14 && fabs(quartic) < 1e-12, buf);
    }

    // 3. camera rays: null, and the observer measures frequency 1
    {
        double worstH = 0, worstE = 0;
        const GeoMetric* ms[4] = { &schw, &kerr, &alc, &vdb };
        double qs[4][4] = { {0, 5, 2, 1}, {0, 3, 1, 0.5}, {0, 0.5, 0.3, 0.1}, {0, 1.2, 0.3, 0.1} };
        double dirs[3][3] = { {1, 0, 0}, {-0.3, 0.8, 0.2}, {0.1, -0.2, -1} };
        for (int i = 0; i < 4; i++) for (int j = 0; j < 3; j++) {
            double p[4]; geo_eulerian_momentum(ms[i], qs[i], dirs[j], p);
            Dual g[10]; geo_ginv_at(ms[i], qs[i], g);
            // Eulerian observer u_mu = (-alpha, 0, 0, 0)  =>  u^mu = g^{mu 0} (-alpha); -p.u = alpha g^{0 mu} p_mu
            double alpha = sqrt(-1 / g[0].f);
            double E = alpha * (g[0].f * p[0] + g[1].f * p[1] + g[2].f * p[2] + g[3].f * p[3]);
            worstH = fmax(worstH, fabs(geo_hamiltonian(ms[i], qs[i], p)));
            worstE = fmax(worstE, fabs(fabs(E) - 1));
        }
        snprintf(buf, sizeof buf, "max |H| %.0e, max |freq - 1| %.0e", worstH, worstE);
        check("Eulerian camera rays are null with frequency 1", worstH < 1e-12 && worstE < 1e-12, buf);
    }

    // 4. Schwarzschild capture threshold b = 3 sqrt(3) M, with both integrators
    {
        double bc = 3 * sqrt(3.0), drift[2] = { 0, 0 };
        int res[2][2];
        for (int tao = 0; tao < 2; tao++)
            for (int k = 0; k < 2; k++) {
                double q[4], p[4];
                incoming_ray(&schw, 60, bc * (k ? 1.002 : 0.998), q, p);
                res[tao][k] = captured(&schw, q, p, 2.02, tao, &drift[tao]);
            }
        snprintf(buf, sizeof buf, "RK45: %s/%s  Tao: %s/%s  (0.998/1.002 b_c)",
                 res[0][0] == 1 ? "in" : "OUT", res[0][1] == 0 ? "out" : "IN",
                 res[1][0] == 1 ? "in" : "OUT", res[1][1] == 0 ? "out" : "IN");
        check("Schwarzschild: captured iff b < 3 sqrt(3) M", res[0][0] == 1 && res[0][1] == 0 && res[1][0] == 1 && res[1][1] == 0, buf);
    }

    // 5. Kerr equatorial photon orbits: prograde rays get closer before capture.
    //    critical b = -a + 6M cos(arccos(-a/M)/3) (prograde), a + 6M cos(arccos(a/M)/3) (retro)
    {
        double a = kp.a, M = kp.M;
        double bpro = -a + 6 * M * cos(acos(-a / M) / 3), bret = a + 6 * M * cos(acos(a / M) / 3);
        double rh = M + sqrt(M * M - a * a);
        int r[4];
        // ray from -x moving +x at y = +b has L_z = x p_y - y p_x = -b p_x < 0: retrograde for a > 0
        for (int k = 0; k < 4; k++) {
            double b = (k < 2 ? -bpro : bret) * (k % 2 ? 1.003 : 0.997);
            double q[4], p[4]; incoming_ray(&kerr, 60, b, q, p);
            r[k] = captured(&kerr, q, p, rh * 1.01, 0, NULL);
        }
        snprintf(buf, sizeof buf, "b_pro %.4f: %s/%s   b_retro %.4f: %s/%s", bpro,
                 r[0] == 1 ? "in" : "OUT", r[1] == 0 ? "out" : "IN", bret, r[2] == 1 ? "in" : "OUT", r[3] == 0 ? "out" : "IN");
        check("Kerr a = 0.9: prograde and retrograde capture thresholds", r[0] == 1 && r[1] == 0 && r[2] == 1 && r[3] == 0, buf);
    }

    // 6. conserved quantities of Kerr (stationary, axisymmetric): p_t and p_phi = x p_y - y p_x,
    //    along a ray that whirls near the photon orbit, both integrators
    {
        double drift[2][2] = { { 0, 0 }, { 0, 0 } };
        double a = kp.a, M = kp.M, bret = a + 6 * M * cos(acos(a / M) / 3);
        for (int tao = 0; tao < 2; tao++) {
            double q[4], p[4]; incoming_ray(&kerr, 30, bret * 1.0005, q, p);
            double E0 = p[0], L0 = q[1] * p[2] - q[2] * p[1], h = 0.05;
            GeoTao s; geo_tao_init(&s, q, p);
            for (int n = 0; n < 200000; n++) {
                double* x = tao ? s.q1 : q; double* pp = tao ? s.p1 : p;
                if (sqrt(x[1]*x[1] + x[2]*x[2]) > 40) break;
                if (tao) geo_tao_step4(&kerr, &s, 0.01, 10.0); else geo_rk45_step(&kerr, q, p, &h, 1e-10);
                drift[tao][0] = fmax(drift[tao][0], fabs(pp[0] - E0));
                drift[tao][1] = fmax(drift[tao][1], fabs(x[1] * pp[2] - x[2] * pp[1] - L0) / fabs(L0));
            }
        }
        snprintf(buf, sizeof buf, "RK45: dE %.0e dL %.0e   Tao: dE %.0e dL %.0e",
                 drift[0][0], drift[0][1], drift[1][0], drift[1][1]);
        check("Kerr: energy and L_z conserved along a ray", fmax(fmax(drift[0][0], drift[0][1]), fmax(drift[1][0], drift[1][1])) < 1e-5, buf);
    }

    // 7. a ray launched along the Schwarzschild photon sphere r = 3M (an unstable orbit,
    //    so it leaves after a few turns): both integrators keep H near 0 while it orbits.
    //    Tao does it at a coarse fixed step with no error control.
    {
        double q[4] = { 0, 3, 0, 0 }, dir[3] = { 0, 1, 0 }, p[4];
        geo_eulerian_momentum(&schw, q, dir, p);
        double qr[4], pr[4]; memcpy(qr, q, 32); memcpy(pr, p, 32);
        GeoTao s; geo_tao_init(&s, q, p);
        double hT = 0, hR = 0, h = 0.1, lam = 0;
        while (lam < 200) {                  // ~ 3 orbits (it is unstable, so it may leave)
            double r = sqrt(s.q1[1]*s.q1[1] + s.q1[2]*s.q1[2] + s.q1[3]*s.q1[3]);
            if (r < 2.2 || r > 20) break;
            geo_tao_step4(&schw, &s, 0.05, 10.0);
            lam += 0.05;
            hT = fmax(hT, fabs(geo_hamiltonian(&schw, s.q1, s.p1)));
        }
        double lr = 0;
        while (lr < 200 && sqrt(qr[1]*qr[1] + qr[2]*qr[2]) > 2.2 && sqrt(qr[1]*qr[1] + qr[2]*qr[2]) < 20) { lr += geo_rk45_step(&schw, qr, pr, &h, 1e-6); hR = fmax(hR, fabs(geo_hamiltonian(&schw, qr, pr))); }
        snprintf(buf, sizeof buf, "max |H|: Tao h=0.05 %.1e, RK45 tol 1e-6 %.1e", hT, hR);
        check("photon sphere orbits: H stays ~0 with both integrators", hT < 1e-4 && hR < 1e-4, buf);
    }

    // 8. Van Den Broeck pocket: light through the centre is delayed by the extra
    //    proper diameter, 2 alpha (Rt + Dt 2/(n+1))
    {
        double y0[4] = { 0, -3, 0, 0 }, p[4] = { -1, 1, 0, 0 }, prev[4], pp[4], h = 1e-3;
        double* q = y0;
        while (q[1] < 3) {
            memcpy(prev, q, 32); memcpy(pp, p, 32);
            double rr = sqrt(q[1]*q[1] + q[2]*q[2] + q[3]*q[3]), B = vdb_B(dual_constant(rr), &vp).f;
            h = fmin(h, 0.002 * B * B);
            geo_rk45_step(&vdb, q, p, &h, 1e-10);
        }
        double t = prev[0] + (q[0] - prev[0]) * (3 - prev[1]) / (q[1] - prev[1]);
        double expect = 6 + 2 * vp.alpha * (vp.Rt + vp.Dt * 2 / (vp.n + 1));
        snprintf(buf, sizeof buf, "t = %.6f, expected %.6f", t, expect);
        check("Van Den Broeck: crossing time = proper diameter", fabs(t - expect) < 1e-4, buf);
    }

    // 9. Alcubierre: inside the flat interior the ship is in free fall, and light
    //    sent sideways from the centre of a superluminal bubble keeps up with it
    //    until the wall (it moves with the bubble: dx/dt = v there)
    {
        double q[4] = { 0, 0, 0, 0 }, dir[3] = { 0, 1, 0 }, p[4], h = 0.01;
        geo_eulerian_momentum(&alc, q, dir, p);
        double worst = 0;
        while (q[2] < 0.8) {
            geo_rk45_step(&alc, q, p, &h, 1e-10);
            worst = fmax(worst, fabs(q[1] - ap.v * q[0]));
        }
        snprintf(buf, sizeof buf, "max |x - v t| = %.1e over y = 0..0.8 (v = %.1f)", worst, ap.v);
        check("Alcubierre: light inside the bubble rides along with it", worst < 1e-6, buf);
    }

    printf(failures ? "\n%d check(s) FAILED\n" : "\nall checks passed\n", failures);
    return failures ? 1 : 0;
}
