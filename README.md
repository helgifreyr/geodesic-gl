# geodesic-gl

Trace light through curved spacetime in a GLSL shader. You write the metric,
the inverse metric g^μν, as one function. geodesic-gl does the rest: it
differentiates the metric with automatic differentiation, integrates the light
rays, and builds the camera rays. Nothing in it knows about black holes or warp
drives.

- GLSL ES 3.0 / GLSL 3.30: runs in **WebGL2** and desktop OpenGL in a plain
  fragment shader (no compute shaders, nothing beyond WebGL2).
- Any metric, including **time-dependent** ones such as a moving warp bubble: time is
  differentiated like the other coordinates.
- Two integrators: adaptive **RK45** (Dormand–Prince) and **Tao's explicit
  symplectic** scheme.
- A **double-precision C copy** of the same code, with checks against known
  physics (capture thresholds, conserved quantities, light delay), for
  testing a metric before it goes to the GPU.

**Demo: https://helgifreyr.github.io/geodesic-gl/**: Schwarzschild, Kerr and an
Alcubierre warp bubble with an optional Van Den Broeck pocket, switchable between
the integrators.

| Kerr, a = 0.9 | Alcubierre bubble at 2.5c, looking forward | Inside a Van Den Broeck pocket (×5) |
|---|---|---|
| ![](images/kerr.jpg) | ![](images/warp.jpg) | ![](images/pocket.jpg) |

The method comes from **FANTASY** (Christian & Chan 2021, see
[References](#references)). FANTASY introduced computing the
metric derivatives by automatic differentiation, so you supply only the metric,
together with Tao's symplectic integrator. geodesic-gl brings that approach to
GPU shaders and adds an adaptive RK45 alongside Tao.

Used by [Warp Journey](https://github.com/helgifreyr/warp-journey), a raytraced
Alcubierre-drive trip.

## Writing a metric

A metric is one GLSL function. Coordinates are `q = (t, x, y, z)`, units are
G = c = 1, and the 10 independent components of the symmetric g^μν are
packed as

    0:g00 1:g01 2:g02 3:g03 4:g11 5:g12 6:g13 7:g22 8:g23 9:g33

Write it with `Dual` arithmetic (`dual_add`, `dual_mul`, `dual_sqrt`, `dual_tanh`, …).
Each Dual carries a value and a derivative, so the code computes ∂g^μν/∂q
alongside g^μν, exactly (to float rounding), with no finite differences.
Schwarzschild in Kerr–Schild coordinates, the whole file:

```glsl
uniform float bh_M;

void metric_ginv(Dual q[4], out Dual g[10]) {
    Dual r  = dual_sqrt(dual_add(dual_add(dual_mul(q[1], q[1]), dual_mul(q[2], q[2])), dual_mul(q[3], q[3])));
    Dual H  = dual_scalar_div(2.0 * bh_M, r);
    Dual l1 = dual_div(q[1], r), l2 = dual_div(q[2], r), l3 = dual_div(q[3], r);
    g[0] = dual_scalar_sub(-1.0, H);
    g[1] = dual_mul(H, l1);  g[2] = dual_mul(H, l2);  g[3] = dual_mul(H, l3);
    g[4] = dual_scalar_sub(1.0, dual_mul(H, dual_mul(l1, l1)));
    g[5] = dual_neg(dual_mul(H, dual_mul(l1, l2)));
    g[6] = dual_neg(dual_mul(H, dual_mul(l1, l3)));
    g[7] = dual_scalar_sub(1.0, dual_mul(H, dual_mul(l2, l2)));
    g[8] = dual_neg(dual_mul(H, dual_mul(l2, l3)));
    g[9] = dual_scalar_sub(1.0, dual_mul(H, dual_mul(l3, l3)));
}
```

`metrics/` has Schwarzschild, Kerr and Alcubierre (with the Van Den Broeck pocket).
Prefer coordinates that stay regular where you need rays (Kerr–Schild rather
than Boyer–Lindquist at a horizon). The camera code needs a spacelike time slice
(g^00 < 0) where the camera is.

## Tracing rays

GLSL has no modules: concatenate or `#include` the files in this order. The demo
resolves `#include "name"` in JavaScript, and Warp Journey does it in C.

```glsl
#include "dual.glsl"
#include "my_metric.glsl"     // defines metric_ginv
#include "geodesic.glsl"
#include "rk45.glsl"          // and/or "tao.glsl"

void main() {
    vec3 dir = ...;                                    // pixel direction, world coordinates
    vec4 q = vec4(tNow, camPos);
    vec4 p = eulerian_null_momentum(q, dir);           // traced backwards from the eye
    float logs = 0.0, h = 0.05;
    for (int i = 0; i < 1000; i++) {
        if (/* your stop test: far away, fell in, ... */) break;
        vec4 nq, np;
        float err = rk45_try(q, p, h, 1e-4, nq, np);
        if (err <= 1.0) {
            // test the segment q.yzw -> nq.yzw against your scene
            q = nq; p = np;
            renormalise(p, logs);
        }
        h = rk45_next_h(h, err);
    }
    // missed everything: look up the sky along normalize(geodesic_velocity(q, p).yzw)
}
```

The loop belongs to you, because hit tests, stop conditions and shading are
scene-specific. `demo/demo.frag` is a complete example with both integrators,
and Warp Journey's `warp.frag` is a bigger one.

### API

| | |
|---|---|
| `glsl/dual.glsl` | `Dual(f, s)`; `dual_const`, `dual_var`, `+ − × ÷` with Duals and scalars, `pow sqrt exp log sin cos tan tanh` |
| `hamilton_rhs(q, p, out dq, out dp)` | Hamilton's equations for H = ½ g^μν p_μ p_ν. Uses 4 Dual evaluations of the metric |
| `eulerian_null_momentum(q, dir)` | the camera ray: past-directed null momentum seen by the normal (Eulerian) observer at q, looking along `dir`. Works for any metric through a 3+1 split; that observer measures frequency 1 |
| `geodesic_velocity(q, p)` | k^μ = g^μν p_ν, the ray's direction |
| `hamiltonian(q, p)` | H. Zero for light; its drift measures integration error |
| `renormalise(p, logs)` | rescales p and accumulates log(scale). Light rays don't depend on the scale of p, and near horizons it would overflow a float |
| `rk45_try(q, p, h, tol, out nq, out np)` → error ratio, `rk45_next_h(h, err)` | Dormand–Prince 5(4), adaptive |
| `TaoState`, `tao_init(q, p)`, `tao_step2/4(s, h, omega)`, `tao_rescale(s, logs)` | Tao's symplectic scheme, 2nd or 4th order |

**Doppler shift:** after `renormalise`, the frequency an emitter with 4-velocity
u_e sees, relative to the camera, is `exp(-logs) / (-p·u_e)`. For an emitter at rest in
the coordinates that is `exp(-logs) / p.x` (p.x is p_t).

## Which integrator

| | RK45 (`rk45.glsl`) | Tao (`tao.glsl`) |
|---|---|---|
| step | adaptive, with error control | fixed |
| strength | handles anything: time-dependent metrics, thin features, superluminal shifts | stays accurate over very long paths with no secular drift in H, energy or angular momentum (oscillates, doesn't wander) |
| weakness | not symplectic: slow drift over very long paths | its two copies of phase space separate when the shift exceeds light speed (warp bubbles). Some (h, ω) pairs resonate and blow up |
| use for | the default; anything moving | stationary metrics with many orbits (black holes) |

For Tao, ω couples the two copies. Keep ω·h well below 1 (0.1–0.3); a larger ω binds
the copies more tightly. Around a mass M = 1, h = 0.01–0.05 with ω = 5–10 worked
well: a Schwarzschild ray's energy error was 7–20× smaller with ω = 10 than with
ω = 1. If you vary h (the demo grows it far from the hole), scale ω with 1/h, or
the copies separate. Varying h breaks the
symplectic property, so do it only where little happens.

## Things that bite

- **Horizons in ingoing coordinates.** Kerr–Schild covers the future horizon,
  not the past one. A camera ray traced backwards toward the hole never crosses
  r₊. It creeps up on r₊ while |p| grows exponentially. Rescale p and call
  r < 1.02 r₊, or log-scale > 12, "fell in".
- **Thin features.** An adaptive step can leap over a wall much thinner than the
  step (the Van Den Broeck pocket's wall, n = 80). Cap the step near such
  features. The pocket's interior also traps light by total internal reflection,
  so give it a step budget and treat running out inside as black.
- **Rays from a symmetric point** are all radial. A camera exactly at the centre
  of a spherical feature sees no distortion from it.
- **Superluminal shifts.** Inside a warp bubble moving faster than light, light
  at the walls blueshifts by hundreds of e-folds: `renormalise` every step, use RK45.
- **Float precision.** Shaders run in single precision. The C copy in `c/` is double
  precision, for checking.

## C reference and checks

`c/` has `dual`, `geodesic` (the same RHS, camera rays, RK45 and Tao, as `geo_*`
functions taking a metric callback) and `metrics` (the example metrics). `make test`
runs `tests/test.c`:

1. autodiff ∂H/∂q matches finite differences, every metric
2. Kerr with a = 0 equals Schwarzschild; Kerr's r(x, y, z) solves its quartic
3. camera rays are null and the camera measures frequency 1
4. Schwarzschild: rays are captured exactly when b < 3√3 M (both integrators)
5. Kerr a = 0.9: prograde and retrograde capture thresholds
   b = ∓a + 6M cos(⅓ arccos(∓a/M))
6. Kerr: energy and L_z conserved along a ray near the photon orbit (both integrators)
7. photon-sphere orbits keep H ≈ 0 (both integrators)
8. Van Den Broeck pocket: light through it is delayed by exactly the extra
   proper diameter, 2α(R̃ + 2Δ̃/(n+1))
9. Alcubierre: light inside the bubble moves with it (x = vt)

## Running the demo locally

Browsers won't fetch shader files from `file://`: `make serve`, then open
http://localhost:8000/demo/. URL parameters such as `?metric=kerr&integ=tao&spin=0.5`
set the controls; `ui=0` hides them.

## References

- P. Christian and C.-k. Chan, *FANTASY: User-Friendly Symplectic Geodesic
  Integrator for Arbitrary Metrics with Automatic Differentiation*,
  ApJ **909**, 67 (2021), [doi:10.3847/1538-4357/abdc28](https://doi.org/10.3847/1538-4357/abdc28),
  [arXiv:2010.02237](https://arxiv.org/abs/2010.02237). The source of the
  method: Hamiltonian geodesics, dual-number autodiff of the metric, Tao's
  integrator for arbitrary metrics.
- M. Tao, *Explicit symplectic approximation of nonseparable Hamiltonians:
  algorithm and long time performance*, Phys. Rev. E **94**, 043303 (2016),
  [arXiv:1609.02212](https://arxiv.org/abs/1609.02212).
- J. R. Dormand and P. J. Prince, *A family of embedded Runge-Kutta formulae*,
  J. Comput. Appl. Math. **6**, 19 (1980).
- M. Alcubierre, Class. Quantum Grav. **11**, L73 (1994), [arXiv:gr-qc/0009013](https://arxiv.org/abs/gr-qc/0009013).
- C. Van Den Broeck, Class. Quantum Grav. **16**, 3973 (1999), [arXiv:gr-qc/9905084](https://arxiv.org/abs/gr-qc/9905084).

## License

MIT, see [LICENSE](LICENSE), with one open question:

`glsl/tao.glsl` and `glsl/dual.glsl` (and their C counterparts `c/dual.*` and the
Tao functions in `c/geodesic.c`) are derived from code ported from
[FANTASY](https://github.com/pierrechristian/FANTASY), which is licensed GPL-3.0.
We're asking FANTASY's authors whether they're happy for this GLSL port to be MIT.
Until that's settled, treat those files as possibly GPL-3.0. The rest of the
library (`geodesic.glsl`, `rk45.glsl`, the metrics, the demo, the rest of `c/`
and the tests) was written independently and is MIT.
