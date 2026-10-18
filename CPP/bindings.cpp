// WASM bindings for the Hawkes simulator.
// "Ogarta thinning.cpp" is compiled alongside this file unchanged.
//
// hawkes_simulate       — fast path, delegates to the original C++ function.
// hawkes_simulate_full  — same algorithm, but also records the thinning
//                         bound Lambda* at every candidate step.

#include <emscripten.h>
#include <cmath>
#include <random>
#include <vector>

// Defined in "Ogarta thinning.cpp"
std::vector<double> simulate_hawkes(double mu, double alpha, double beta,
                                     double T, unsigned seed);

static std::vector<double> g_events;

// Lambda* step function: interleaved (time, bound) pairs.
// The bound M is constant on [time_i, time_{i+1}).
static std::vector<double> g_bound;

extern "C" {

// ── Fast path (events only) ──
EMSCRIPTEN_KEEPALIVE
int hawkes_simulate(double mu, double alpha, double beta, double T, unsigned int seed) {
    g_events = simulate_hawkes(mu, alpha, beta, T, seed);
    return static_cast<int>(g_events.size());
}

EMSCRIPTEN_KEEPALIVE
double* hawkes_get_events() {
    return g_events.data();
}

// ── Full path (events + Lambda*) ──
// Re-implements the Ogata thinning algorithm to capture the bound at every
// candidate step (accepted and rejected).  The event sequence is identical
// to the original for the same seed.
EMSCRIPTEN_KEEPALIVE
int hawkes_simulate_full(double mu, double alpha, double beta,
                         double T, unsigned int seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> U(0.0, 1.0);

    g_events.clear();
    g_bound.clear();

    double t      = 0.0;
    double lambda = mu;

    // Initial bound
    g_bound.push_back(0.0);
    g_bound.push_back(lambda);

    const int CAP = 12000;

    while (static_cast<int>(g_events.size()) < CAP) {
        double M = lambda;
        double s = t - std::log(U(rng)) / M;
        if (s > T) break;

        double lambda_s = mu + (lambda - mu) * std::exp(-beta * (s - t));

        if (U(rng) * M <= lambda_s) {
            g_events.push_back(s);
            lambda = lambda_s + alpha;
        } else {
            lambda = lambda_s;
        }

        // Record the new bound that starts at candidate time s
        g_bound.push_back(s);
        g_bound.push_back(lambda);

        t = s;
    }

    return static_cast<int>(g_events.size());
}

EMSCRIPTEN_KEEPALIVE
double* hawkes_get_bound() {
    return g_bound.data();
}

EMSCRIPTEN_KEEPALIVE
int hawkes_get_bound_len() {
    return static_cast<int>(g_bound.size());
}

}
