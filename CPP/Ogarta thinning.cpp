// Ogata (1981) thinning algorithm, univariate Hawkes process,
// exponential kernel phi(u) = alpha * exp(-beta * u).
//
//   lambda(t) = mu + sum_{t_i < t} alpha * exp(-beta (t - t_i))
//
// Reference: Y. Ogata, "On Lewis' simulation method for point processes,"
// IEEE Trans. Information Theory, IT-27(1), 23-31, 1981. (Algorithm 2)

#include <cmath>
#include <random>
#include <vector>

std::vector<double> simulate_hawkes(double mu, double alpha, double beta,
                                     double T, unsigned seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> U(0.0, 1.0);

    std::vector<double> events;
    events.reserve(static_cast<size_t>(2.0 * mu * T / (1.0 - alpha / beta)));

    double t = 0.0;       // current time
    double lambda = mu;   // lambda(t^+) : intensity just after the last event

    while (true) {
        double M = lambda;                       // bound: valid until the next event,
                                                   // since lambda only decays in between
        double s = t - std::log(U(rng)) / M;      // candidate: s = t + Exp(M)
        if (s > T) break;

        // lambda(s^-): decay the post-jump value from t to s
        double lambda_s = mu + (lambda - mu) * std::exp(-beta * (s - t));

        if (U(rng) * M <= lambda_s) {             // accept w.p. lambda(s^-)/M
            events.push_back(s);
            lambda = lambda_s + alpha;            // jump: event adds alpha
        } else {
            lambda = lambda_s;                    // reject: no jump, just decay
        }
        t = s;                                    // advance either way
    }
    return events;
}