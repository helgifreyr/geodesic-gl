// geodesic-gl demo: one fragment shader per pixel. index.html prepends
// "#version 300 es", picks the metric file and integrator with #defines,
// and resolves the #includes.
precision highp float;
out vec4 fragColor;

uniform vec2  resolution;
uniform vec3  camPos, camRight, camUp, camFwd;
uniform float tanHalfFov;
uniform int   maxSteps;
uniform float tol;          // RK45 tolerance
uniform float taoH, taoOmega;
uniform float diskOn, gridOn, exposure;

#include "dual.glsl"
#include METRIC_FILE
#include "geodesic.glsl"
#include "rk45.glsl"
#include "tao.glsl"

// ---- scenery (art, not physics) -------------------------------------------------------
float hash13(vec3 p) { p = fract(p * 0.1031); p += dot(p, p.zyx + 31.32); return fract((p.x + p.y) * p.z); }

vec3 sky(vec3 d) {
    d = normalize(d);
    vec3 col = vec3(0.0);
    // stars: one candidate per cell of a 3-D grid on the direction
    for (int s = 0; s < 2; s++) {
        float sc = s == 0 ? 90.0 : 220.0;
        vec3 c = floor(d * sc);
        float h = hash13(c + float(s) * 17.0);
        if (h > 0.985) {
            vec3 sp = (c + vec3(hash13(c + 1.3), hash13(c + 2.7), hash13(c + 4.1))) / sc;
            float dist = length(d - normalize(sp)) * sc;
            vec3 tint = mix(vec3(1.0, 0.75, 0.55), vec3(0.65, 0.8, 1.0), hash13(c + 9.0));
            col += tint * (s == 0 ? 2.5 : 1.0) * exp(-dist * dist * 18.0);
        }
    }
    // a faint band, so lensing of the background shows even between stars
    float band = exp(-pow(d.z * 3.0 + 0.4 * sin(atan(d.y, d.x) * 2.0), 2.0));
    col += vec3(0.020, 0.016, 0.030) * band + vec3(0.002, 0.0025, 0.004);
    if (gridOn > 0.5) {
        // longitude / latitude lines every 15 degrees
        float lon = atan(d.y, d.x) / 6.2831853 * 24.0, lat = asin(clamp(d.z, -1.0, 1.0)) / 3.14159265 * 12.0;
        float w = max(1.0 - abs(fract(lon) - 0.5) * 2.0, 1.0 - abs(fract(lat) - 0.5) * 2.0);
        col += vec3(0.25, 0.45, 0.35) * smoothstep(0.97, 1.0, w);
    }
    return col;
}

vec3 doppler_tint(vec3 c, float D) {
    float s = clamp(log2(D), -4.0, 4.0);
    vec3 t = s > 0.0 ? mix(vec3(1.0), vec3(0.45, 0.7, 1.8), min(s / 2.5, 1.0))
                     : mix(vec3(1.0), vec3(1.9, 0.55, 0.18), min(-s / 2.5, 1.0));
    return c * t * clamp(pow(D, 0.8), 0.0, 2.5);
}

#ifdef BLACK_HOLE
// thin disk in the plane z = 0 (the spin's equator): just a pattern, no physics
vec3 disk(vec3 x) {
    float r = length(x.xy), rIn = 3.0 * bh_M, rOut = 14.0 * bh_M;
    float u = (r - rIn) / (rOut - rIn);
    float a = atan(x.y, x.x);
    float rings = 0.6 + 0.4 * sin(r * 6.0 + 2.0 * sin(a * 3.0 + r));
    vec3 hot = mix(vec3(1.0, 0.95, 0.85), vec3(1.0, 0.45, 0.12), sqrt(u));
    float edge = smoothstep(0.0, 0.05, u) * smoothstep(1.0, 0.7, u);
    return hot * rings * edge * 2.2 * (1.0 - 0.7 * u);
}
bool in_disk(vec3 x) { float r = length(x.xy); return r > 3.0 * bh_M && r < 14.0 * bh_M; }
#endif

#ifdef WARP
// a few static planets around the route, so motion through space is visible
const vec4 planets[4] = vec4[4](vec4(40.0, 6.0, -3.0, 2.5), vec4(25.0, -9.0, 4.0, 1.5),
                          vec4(-30.0, 5.0, 2.0, 2.0), vec4(12.0, 0.0, -14.0, 3.0));
bool hit_planet(vec3 a, vec3 s, out vec3 n, out int id, out float tHit) {
    tHit = 2.0; id = -1;
    for (int i = 0; i < 4; i++) {
        vec3 oc = a - planets[i].xyz;
        float A = dot(s, s), B = dot(oc, s), C = dot(oc, oc) - planets[i].w * planets[i].w;
        float disc = B * B - A * C;
        if (disc < 0.0) continue;
        float t = (-B - sqrt(disc)) / A;
        if (t >= 0.0 && t < tHit) { tHit = t; id = i; n = normalize(oc + s * t); }
    }
    return id >= 0;
}
vec3 planet_colour(int id, vec3 n) {
    vec3 base = id == 0 ? vec3(0.8, 0.5, 0.3) : id == 1 ? vec3(0.3, 0.55, 0.9) : id == 2 ? vec3(0.7, 0.75, 0.6) : vec3(0.85, 0.3, 0.35);
    float l = max(dot(n, normalize(vec3(-0.4, 0.6, 0.7))), 0.0);
    float bands = 0.8 + 0.2 * sin(n.z * 18.0 + float(id));
    return base * bands * (0.08 + 1.2 * l);
}
#endif

vec3 aces(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }

// one integration step, whichever integrator is compiled in. Returns false if
// the step was rejected (RK45 only); q, p advance on success.
#ifdef INTEGRATOR_TAO
TaoState ts;
#endif
float hNext;
bool step_ray(inout vec4 q, inout vec4 p, float hmax, inout float logs) {
#ifdef INTEGRATOR_TAO
    tao_step4(ts, hmax, taoOmega * taoH / hmax);   // keep omega h fixed, or the copies separate
    if (length(ts.p1.yzw) > 8.0) tao_rescale(ts, logs);
    q = ts.q1; p = ts.p1;
    return true;
#else
    float h = min(hNext, hmax);
    vec4 nq, np;
    float err = rk45_try(q, p, h, tol, nq, np);
    hNext = rk45_next_h(h, err);
    if (err > 1.0) return false;
    q = nq; p = np;
    renormalise(p, logs);
    return true;
#endif
}

void main() {
    vec2 uv = (2.0 * gl_FragCoord.xy - resolution) / resolution.y;
    vec3 dir = normalize(camFwd + tanHalfFov * (uv.x * camRight + uv.y * camUp));

    vec4 q = vec4(0.0, camPos);
    vec4 p = eulerian_null_momentum(q, dir);   // past-directed: we trace light back from the eye
    float logs = 0.0;
    hNext = 0.05;
#ifdef INTEGRATOR_TAO
    ts = tao_init(q, p);
#endif
    vec3 col = vec3(0.0);
    bool done = false;

    for (int it = 0; it < 4000; it++) {
        if (it >= maxSteps) break;
        vec4 k = geodesic_velocity(q, p);
#ifdef BLACK_HOLE
        float r = metric_radius(q.yzw);
        if (r < metric_horizon_radius() * 1.02 || logs > 12.0) { done = true; break; }   // fell in: black
        if (r > 80.0 * bh_M && dot(q.yzw, k.yzw) > 0.0) break;               // far and leaving
#ifdef INTEGRATOR_TAO
        float hmax = taoH * max(1.0, r / (6.0 * bh_M));                       // fixed near the hole
#else
        float hmax = 0.15 * r;
#endif
#else
        vec3 c = alc_comoving(q), kc = k.yzw - alc_v * k.x * vec3(1.0, 0.0, 0.0);
        float r = length(c);
        if (r > metric_influence_radius() && dot(c, kc) > 0.0) break;        // flat from here on
        float hmax = r > metric_influence_radius() ? max(0.2, r - metric_influence_radius()) : 1.0;
        if (vdb_alpha > 0.0 && r < vdb_R + vdb_D + 0.3) {
            float B = vdb_B(dual_const(r)).f;                                 // don't jump the pocket wall
            hmax = min(hmax, B * B * 0.01);
        }
#ifdef INTEGRATOR_TAO
        hmax = min(hmax, taoH);
#endif
#endif
        vec4 q0 = q;
        if (!step_ray(q, p, hmax, logs)) continue;
#ifdef BLACK_HOLE
        if (diskOn > 0.5 && q0.w * q.w <= 0.0) {                              // crossed the equator
            float f = q0.w / (q0.w - q.w);
            vec3 x = mix(q0.yzw, q.yzw, f);
            if (in_disk(x)) { col = disk(x); done = true; break; }
        }
#else
        vec3 n; int id; float tHit;
        if (hit_planet(q0.yzw, q.yzw - q0.yzw, n, id, tHit)) {
            col = doppler_tint(planet_colour(id, n), exp(-logs) / max(p.x, 1e-6));
            done = true; break;
        }
        if (abs(logs) > 12.0) { col = logs > 0.0 ? vec3(0.0) : vec3(6.0, 7.0, 9.0); done = true; break; }
#endif
    }

#ifdef WARP
    // out of steps inside the pocket: light bouncing off its wall (total internal reflection)
    if (!done && vdb_alpha > 0.0 && length(alc_comoving(q)) < vdb_R + vdb_D) done = true;
#endif
    if (!done) {
        vec4 k = geodesic_velocity(q, p);
        vec3 d = normalize(k.yzw);
#ifdef BLACK_HOLE
        col = sky(d);
#else
        vec3 n; int id; float tHit;
        if (hit_planet(q.yzw, d * 1e4, n, id, tHit)) col = planet_colour(id, n);
        else col = sky(d);
        col = doppler_tint(col, exp(-logs) / max(p.x, 1e-6));
#endif
    }
    col = aces(col * exposure);
    fragColor = vec4(pow(col, vec3(1.0 / 2.2)), 1.0);
}
