// Exact flights on the Freudenthal simplices of a rectangular lattice.
// Only the d+1 vertices of the current simplex are retained.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {
double exit_time(double distance, double velocity, double acceleration) {
    const double inf = std::numeric_limits<double>::infinity();
    distance = std::max(0., distance);
    if (velocity >= 0 && acceleration >= 0) return inf;
    double disc = velocity * velocity - 2 * acceleration * distance;
    if (disc <= 0) return inf;
    double root = std::sqrt(disc);
    return velocity < 0 ? 2 * distance / (root - velocity)
                        : -(root + velocity) / acceleration;
}

struct Vertex {
    std::vector<double> logits;
    double penalty = 0.;
    double value = 0.;

    explicit Vertex(int observations) : logits(observations, 0.) {}

    void evaluate() {
        value = penalty;
        for (double t : logits)
            value += std::max(t, 0.) + std::log1p(std::exp(-std::abs(t)));
    }

    void shift(const Vertex& other, const double* column,
               double dx, double dpenalty) {
        penalty = other.penalty + dpenalty;
        for (size_t i = 0; i < logits.size(); ++i)
            logits[i] = other.logits[i] - column[i] * dx;
        evaluate();
    }
};

int flight(int d, int n, int knots, const double* design,
           const double* grid_x, const double* grid_penalty,
           const double* centre, const double* spacing,
           double* q, double* v, double duration,
           int& pieces, double& energy_error) {
    std::vector<int> base(d), order(d);
    std::vector<double> z(d), u(d), acceleration(d);
    std::vector<Vertex> vertices(d + 1, Vertex(n));
    int offset = knots / 2;

    auto x = [&](int j, int k) { return grid_x[j * knots + k]; };
    auto penalty = [&](int j, int k) { return grid_penalty[j * knots + k]; };
    auto shift = [&](Vertex& target, const Vertex& source, int j, int from, int to) {
        target.shift(source, design + j * n, x(j, to) - x(j, from),
                     penalty(j, to) - penalty(j, from));
    };
    auto in_grid = [&](int j) { return base[j] >= 0 && base[j] + 1 < knots; };

    for (int j = 0; j < d; ++j) {
        double t = (q[j] - centre[j]) / spacing[j] + offset;
        base[j] = int(std::floor(t));
        if (!in_grid(j)) return 1;
        z[j] = t - base[j];
        u[j] = v[j] / spacing[j];
        order[j] = j;
        vertices[0].penalty += penalty(j, base[j]);
        double coordinate = x(j, base[j]);
        for (int i = 0; i < n; ++i)
            vertices[0].logits[i] -= design[j * n + i] * coordinate;
    }
    std::sort(order.begin(), order.end(), [&](int j, int k) { return z[j] > z[k]; });
    vertices[0].evaluate();
    for (int i = 0; i < d; ++i) {
        int j = order[i];
        shift(vertices[i + 1], vertices[i], j, base[j], base[j] + 1);
    }

    auto energy = [&]() {
        double value = vertices[0].value;
        for (int i = 0; i < d; ++i)
            value += (vertices[i + 1].value - vertices[i].value) * z[order[i]];
        for (int j = 0; j < d; ++j) {
            double velocity = u[j] * spacing[j];
            value += .5 * velocity * velocity;
        }
        return value;
    };
    double start_energy = energy();
    double remaining = duration;
    pieces = 0;
    while (remaining > 0.) {
        if (++pieces > 2000000) return 2;
        for (int i = 0; i < d; ++i) {
            int j = order[i];
            acceleration[j] = -(vertices[i + 1].value - vertices[i].value)
                              / (spacing[j] * spacing[j]);
            if (!std::isfinite(acceleration[j])) return 3;
        }
        // The d+1 simplex faces are the two extreme fractions and the
        // equalities between consecutive fractions in descending order.
        double dt = remaining;
        int face = -1;
        for (int i = 0; i <= d; ++i) {
            double t;
            if (i == 0) {
                int j = order[0];
                t = exit_time(1 - z[j], -u[j], -acceleration[j]);
            } else if (i == d) {
                int j = order[d - 1];
                t = exit_time(z[j], u[j], acceleration[j]);
            } else {
                int j = order[i - 1], k = order[i];
                t = exit_time(z[j] - z[k], u[j] - u[k],
                              acceleration[j] - acceleration[k]);
            }
            if (t < dt) {
                dt = t;
                face = i;
            }
        }
        for (int j = 0; j < d; ++j) {
            z[j] += dt * (u[j] + .5 * dt * acceleration[j]);
            u[j] += dt * acceleration[j];
        }
        remaining -= dt;
        if (face < 0) break;

        // Adjacent simplices share d vertices. Reuse their logits and
        // evaluate the one new vertex via a single covariate column.
        if (face == 0) {
            int j = order[0];
            ++base[j];
            if (!in_grid(j)) return 1;
            z[j] -= 1;
            std::rotate(order.begin(), order.begin() + 1, order.end());
            std::rotate(vertices.begin(), vertices.begin() + 1, vertices.end());
            shift(vertices[d], vertices[d - 1], j, base[j], base[j] + 1);
        } else if (face == d) {
            int j = order[d - 1];
            --base[j];
            if (!in_grid(j)) return 1;
            z[j] += 1;
            std::rotate(order.begin(), order.end() - 1, order.end());
            std::rotate(vertices.begin(), vertices.end() - 1, vertices.end());
            shift(vertices[0], vertices[1], j, base[j] + 1, base[j]);
        } else {
            std::swap(order[face - 1], order[face]);
            int j = order[face - 1];
            shift(vertices[face], vertices[face - 1], j, base[j], base[j] + 1);
        }
        if (z[order[0]] > 1 + 1e-7 || z[order[d - 1]] < -1e-7) return 4;
        for (int i = 1; i < d; ++i)
            if (z[order[i - 1]] + 1e-7 < z[order[i]]) return 4;
    }
    energy_error = energy() - start_energy;
    if (!std::isfinite(energy_error)) return 3;
    for (int j = 0; j < d; ++j) {
        q[j] = centre[j] + spacing[j] * (base[j] - offset + z[j]);
        v[j] = spacing[j] * u[j];
    }
    return 0;
}
}  // namespace

extern "C" int fly_batch(int samples, int d, int observations, int knots,
                         const double* design, const double* grid_x,
                         const double* grid_penalty, const double* centre,
                         const double* spacing, double* q, double* v,
                         const double* duration, int* pieces, double* errors,
                         int* failure) {
    for (int i = 0; i < samples; ++i) {
        int status = flight(d, observations, knots, design, grid_x, grid_penalty,
                            centre, spacing, q + i * d, v + i * d, duration[i],
                            pieces[i], errors[i]);
        if (status) {
            *failure = i;
            return status;
        }
    }
    return 0;
}
