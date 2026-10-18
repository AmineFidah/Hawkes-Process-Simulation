// Thin WASM bindings — links to the simulation in "Ogarta thinning.cpp"
// which is compiled alongside this file unchanged.

#include <emscripten.h>
#include <vector>

// Defined in "Ogarta thinning.cpp"
std::vector<double> simulate_hawkes(double mu, double alpha, double beta,
                                     double T, unsigned seed);

static std::vector<double> g_events;

extern "C" {

EMSCRIPTEN_KEEPALIVE
int hawkes_simulate(double mu, double alpha, double beta, double T, unsigned int seed) {
    g_events = simulate_hawkes(mu, alpha, beta, T, seed);
    return static_cast<int>(g_events.size());
}

EMSCRIPTEN_KEEPALIVE
double* hawkes_get_events() {
    return g_events.data();
}

}
