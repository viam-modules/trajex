#include <viam/trajex/totg/trajectory.hpp>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <iomanip>
#include <iterator>
#include <limits>
#include <optional>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#if __has_include(<xtensor/core/xnoalias.hpp>)
#include <xtensor/core/xnoalias.hpp>
#include <xtensor/reducers/xnorm.hpp>
#else
#include <xtensor/xnoalias.hpp>
#include <xtensor/xnorm.hpp>
#endif

#include <viam/trajex/totg/path.hpp>
#include <viam/trajex/totg/private/phase_plane_slope.hpp>
#include <viam/trajex/totg/uniform_sampler.hpp>
#include <viam/trajex/types/arc_length.hpp>
#include <viam/trajex/types/arc_operations.hpp>
#include <viam/trajex/types/arc_velocity.hpp>
#include <viam/trajex/types/epsilon.hpp>
#include <viam/trajex/types/xt.hpp>

namespace viam::trajex::totg {

// Verify that trajectory::sampled satisfies range concepts (using uniform_sampler as concrete type)
static_assert(std::ranges::range<trajectory::sampled<uniform_sampler>>);
static_assert(std::ranges::input_range<trajectory::sampled<uniform_sampler>>);
static_assert(std::ranges::view<trajectory::sampled<uniform_sampler>>);

namespace {

// Internal representation of a switching point.
struct switching_point {
    trajectory::phase_point point;
    trajectory::switching_point_kind kind;
    std::optional<arc_acceleration> forward_accel = std::nullopt;
    std::optional<arc_acceleration> backward_accel = std::nullopt;

    // Unlike the switching points the searches find, the end of the path has a known forward
    // acceleration. The trajectory ends there at rest, so it is zero. Backward integration records a
    // missing forward acceleration as NaN for forward integration to fill in later. Nothing integrates
    // forward from the end of the path, so without it the terminal integration point would be left
    // holding that NaN.
    static constexpr switching_point path_end(arc_length path_length) noexcept {
        return {.point = {.s = path_length, .s_dot = arc_velocity{0.0}},
                .kind = trajectory::switching_point_kind::k_path_end,
                .forward_accel = arc_acceleration{0.0}};
    }

    // The trajectory starts at rest at the beginning of the path. Its forward acceleration is left
    // for forward integration to determine, as for any switching point it starts from.
    static constexpr switching_point path_begin() noexcept {
        return {.point = {.s = arc_length{0.0}, .s_dot = arc_velocity{0.0}}, .kind = trajectory::switching_point_kind::k_path_begin};
    }

    // At a tangent discontinuity the velocity limit drops to zero at the boundary itself. The
    // trajectory must pass through it at rest (`Divergent Behavior 4`). Other discontinuous velocity
    // limits switch at a velocity the limit curves determine, and are built where they are found.
    static constexpr switching_point tangent_discontinuity(arc_length boundary) noexcept {
        return {.point = {.s = boundary, .s_dot = arc_velocity{0.0}},
                .kind = trajectory::switching_point_kind::k_discontinuous_velocity_limit};
    }
};

// Holds the most recent switching point of each type across iterations of the main integration loop.
// Avoids redundant searches: when both types are searched but only the earlier one is consumed, the
// later one is retained and reused on the next call. Each entry also bounds the search range of the
// opposite type.
struct switching_point_cache {
    std::optional<switching_point> next_accel;
    std::optional<switching_point> next_vel;
};

// The joint that sets the joint velocity limit curve at a point, with its path derivatives there,
// which is everything the curve's slope (Eq. 37) needs.
struct limiting_joint {
    std::size_t index;
    double q_prime;
    double q_double_prime;
};

struct joint_velocity_limit {
    arc_velocity limit;
    limiting_joint limiting;
};

// Joint velocity limit curve (Kunz & Stilman Eq. 36): min_i q_dot_max(i) / |q'(i)|. The limiting
// joint is the lowest-numbered one at the minimum.
//
// A joint only constrains s_dot if it moves along the path, so we skip it only when q'(i) is exactly
// zero. A joint with a tiny q'(i) still contributes a real bound, just a large one. The tangent is a
// unit vector, so some joint is always moving. The limiting joint therefore always has q'(i) != 0.
[[gnu::pure]] joint_velocity_limit compute_joint_velocity_limit(const xvector<>& q_prime,
                                                                const xvector<>& q_double_prime,
                                                                const xvector<>& q_dot_max) noexcept {
    double min_limit = std::numeric_limits<double>::infinity();
    std::size_t limiting = 0;
    for (size_t i = 0; i < q_prime.size(); ++i) {
        if (q_prime(i) == 0.0) {
            continue;
        }
        const double limit = q_dot_max(i) / std::abs(q_prime(i));
        if (limit < min_limit) {
            min_limit = limit;
            limiting = i;
        }
    }
    return {arc_velocity{min_limit}, {limiting, q_prime(limiting), q_double_prime(limiting)}};
}

// The TCP velocity limit at a point, v_TCP / ||J_v(q)*f'(s)||, together with the evaluator's
// result it was computed from, which the limit curve's slope also needs. Keeping that result means
// the slope is taken from the same evaluation as the value, rather than from a second call.
struct tcp_velocity_limit {
    arc_velocity limit;
    std::optional<trajectory::tcp_limits::linear_speed_per_arc_velocity> ratio;
};

// The limit is +inf where the evaluator says the TCP is not moving relative to the path, or where
// the ratio is below epsilon, so that the TCP limit does not constrain there. A ratio that is not
// a real one means the evaluator is broken, and we refuse it rather than guess what it meant.
tcp_velocity_limit compute_tcp_velocity_limit(const xvector<>& q,
                                              const xvector<>& q_prime,
                                              const xvector<>& q_double_prime,
                                              const trajectory::tcp_limits& tcp,
                                              class epsilon epsilon) {
    auto r = tcp.evaluator(q, q_prime, q_double_prime);
    if (r && (!std::isfinite(r->value) || r->value < 0.0)) {
        throw std::runtime_error{"compute_tcp_velocity_limit: evaluator returned a TCP speed ratio of " + std::to_string(r->value) +
                                 ", which must be finite and non-negative"};
    }
    if (!r || r->value < static_cast<double>(epsilon)) {
        return {arc_velocity{std::numeric_limits<double>::infinity()}, r};
    }
    return {arc_velocity{tcp.max_linear_speed / r->value}, r};
}

// One pair term of the acceleration limit curve (Kunz & Stilman Eq. 31). We hold the square of the
// term as a numerator and a cross term:
//
//     s_dot^2 <= (a_i |f'_j| + a_j |f'_i|) / |f''_i f'_j - f''_j f'_i|
//
// This is Eq. 29 with its inner denominators cleared. We multiply its numerator and denominator by
// |f'_i| |f'_j|, and since |x| |y| = |x y| the product moves inside the absolute value. That is exact
// wherever Eq. 29 is defined, which is where f'_i and f'_j are both nonzero.
//
// The paper's form divides by f', so it needs Eq. 20 as a separate case for a stationary joint. A
// threshold standing in for that zero would make the curve a different function near each joint
// extremum. This form never divides by f', and setting f'_i = 0 in it gives the paper's other cases
// directly. If f''_i != 0, the term reduces to a_i / |f''_i|, which is Eq. 20. If f''_i = 0 too, the
// cross term is zero and the joint constrains nothing, as the paper says of that case. The tangent is
// a unit vector, so a stationary joint always has a moving joint to pair with. The pair terms alone
// are therefore all of Eq. 31.
//
// A pair imposes no constraint when the cross term is zero, and we return nullopt there. For two
// moving joints that means their curvature ratios are equal. Two stationary joints also land here,
// and lose nothing by being skipped.
[[gnu::pure]] auto compute_acceleration_limit_pair_term(
    const xvector<>& q_prime, const xvector<>& q_double_prime, const xvector<>& q_ddot_max, size_t i, size_t j) noexcept {
    struct result {
        double numerator;
        double cross;
    };

    const auto cross = std::abs((q_double_prime(i) * q_prime(j)) - (q_double_prime(j) * q_prime(i)));
    if (cross == 0.0) {
        return std::optional<result>{};
    }
    return std::optional{result{
        .numerator = (q_ddot_max(i) * std::abs(q_prime(j))) + (q_ddot_max(j) * std::abs(q_prime(i))),
        .cross = cross,
    }};
}

// The acceleration limit curve (Kunz & Stilman Eq. 31). The TCP limit does not affect it.
[[gnu::pure]] arc_velocity compute_acceleration_limit(const xvector<>& q_prime,
                                                      const xvector<>& q_double_prime,
                                                      const xvector<>& q_ddot_max) noexcept {
    // Compute the path velocity limit imposed by joint acceleration constraints (equation 31).
    // This is the acceleration limit curve in the phase plane. The derivation in the paper
    // converts joint acceleration bounds into constraints on path velocity by considering
    // the centripetal acceleration term q''(s)*s_dot^2 that appears when following a curved
    // path. The result is a set of downward-facing parabolas centered at the origin, and we
    // take the minimum of their positive bounds to find the feasible path velocity.
    //
    // Eq. 31 written out directly takes a sqrt for every bound inside the loops below. Since sqrt
    // is monotone, we take the minimum over squared velocities instead and convert only the
    // result. There is no strong type for squared arc velocity, so these stay double until then.
    auto s_dot_max_accel_sq = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < q_prime.size(); ++i) {
        for (size_t j = i + 1; j < q_prime.size(); ++j) {
            if (const auto term = compute_acceleration_limit_pair_term(q_prime, q_double_prime, q_ddot_max, i, j)) {
                s_dot_max_accel_sq = std::min(s_dot_max_accel_sq, term->numerator / term->cross);
            }
        }
    }

    return arc_velocity{std::sqrt(s_dot_max_accel_sq)};
}

// Every limit curve at one point on the path, with what the velocity curve's slope needs from that
// same evaluation, so that compute_velocity_limit_slope cannot pair a value from one point with a
// slope from another. joint is the Kunz & Stilman Eq. 36 per-DOF limit, tcp is the TCP limit (+inf
// where there is none or the TCP does not move), and s_dot_max_vel is their minimum. s_dot_max_acc
// is the acceleration limit curve, which the TCP limit does not affect.
struct limit_curves {
    arc_velocity s_dot_max_acc;
    arc_velocity s_dot_max_vel;
    arc_velocity joint;
    arc_velocity tcp;
    limiting_joint limiting;
    std::optional<trajectory::tcp_limits::linear_speed_per_arc_velocity> tcp_ratio;
};

// The joint limit curves only. Without a TCP limit these are all the limit curves there are.
[[nodiscard]] limit_curves compute_joint_limit_curves(const xvector<>& q_prime,
                                                      const xvector<>& q_double_prime,
                                                      const trajectory::options& opt) {
    const auto joint = compute_joint_velocity_limit(q_prime, q_double_prime, opt.max_velocity);
    return {
        .s_dot_max_acc = compute_acceleration_limit(q_prime, q_double_prime, opt.max_acceleration),
        .s_dot_max_vel = joint.limit,
        .joint = joint.limit,
        .tcp = arc_velocity{std::numeric_limits<double>::infinity()},
        .limiting = joint.limiting,
        .tcp_ratio = std::nullopt,
    };
}

// The limit curves at geometry the caller supplies, for where a cursor cannot provide it: one-sided
// derivatives at a segment boundary, or a point other than the cursor's position.
[[nodiscard]] limit_curves compute_limit_curves(const xvector<>& q,
                                                const xvector<>& q_prime,
                                                const xvector<>& q_double_prime,
                                                const trajectory::options& opt) {
    auto curves = compute_joint_limit_curves(q_prime, q_double_prime, opt);
    if (opt.tcp.has_value()) {
        auto tcp = compute_tcp_velocity_limit(q, q_prime, q_double_prime, *opt.tcp, opt.epsilon);
        curves.tcp = tcp.limit;
        curves.tcp_ratio = std::move(tcp.ratio);
        curves.s_dot_max_vel = std::min(curves.joint, curves.tcp);
    }
    return curves;
}

// The limit curves at a cursor's position. Either kind of cursor computes the configuration only
// when asked for it, and only the TCP limit needs it, so it is not read without one. A rich cursor
// lends its geometry by reference, where a plain one returns copies.
template <cursor_like C>
[[nodiscard]] limit_curves compute_limit_curves(const C& cursor, const trajectory::options& opt) {
    if constexpr (rich_cursor_like<C>) {
        if (!opt.tcp.has_value()) {
            return compute_joint_limit_curves(cursor.tangent_ref(), cursor.curvature_ref(), opt);
        }
        return compute_limit_curves(cursor.configuration_ref(), cursor.tangent_ref(), cursor.curvature_ref(), opt);
    } else {
        const auto q_prime = cursor.tangent();
        const auto q_double_prime = cursor.curvature();
        if (!opt.tcp.has_value()) {
            return compute_joint_limit_curves(q_prime, q_double_prime, opt);
        }
        return compute_limit_curves(cursor.configuration(), q_prime, q_double_prime, opt);
    }
}

// Computes the algebraic acceleration bounds without checking feasibility. The acceleration
// bounds are well-defined and continuous above the limit curve, so this is safe to call at any
// phase plane position. Used by the backward integration bisection solve, where evaluation above
// the limit curve is expected during bracket probing.
[[gnu::pure]] trajectory::acceleration_bounds compute_acceleration_bounds_unchecked(const xvector<>& q_prime,
                                                                                    const xvector<>& q_double_prime,
                                                                                    arc_velocity s_dot,
                                                                                    const xvector<>& q_ddot_max,
                                                                                    class epsilon epsilon) noexcept {
    arc_acceleration s_ddot_min{-std::numeric_limits<double>::infinity()};
    arc_acceleration s_ddot_max{std::numeric_limits<double>::infinity()};

    // Each joint independently constrains the feasible range of path acceleration.
    // From the chain rule q''(t) = q'(s)*s_ddot + q''(s)*s_dot^2, we can solve for s_ddot given
    // the constraint -q_ddot_max <= q''(t) <= q_ddot_max. The centripetal term q''(s)*s_dot^2 is
    // already "using up" part of the acceleration budget at the current path velocity, which tightens
    // the bounds on how much path acceleration we can apply. Each joint shrinks the feasible region,
    // so we take the intersection by using max for lower bounds and min for upper bounds.
    for (size_t i = 0; i < q_prime.size(); ++i) {
        if (std::abs(q_prime(i)) < epsilon) {
            continue;
        }

        // We don't have a strong type for squared velocity, so step out
        // of the strong types for a moment to compute `centripetal_term`.
        const auto s_dot_double = static_cast<double>(s_dot);
        const auto centripetal_term = q_double_prime(i) * (s_dot_double * s_dot_double);

        // Per equations 22-23: acceleration limit terms use |q'(s)|, centripetal term uses signed q'(s)
        const auto min_from_joint = ((-q_ddot_max(i)) / std::abs(q_prime(i))) - (centripetal_term / q_prime(i));
        s_ddot_min = std::max(s_ddot_min, arc_acceleration{min_from_joint});

        const auto max_from_joint = (q_ddot_max(i) / std::abs(q_prime(i))) - (centripetal_term / q_prime(i));
        s_ddot_max = std::min(s_ddot_max, arc_acceleration{max_from_joint});
    }

    return {s_ddot_min, s_ddot_max};
}

// The path accelerations valid at both ends of a step taken at constant acceleration from (s_P, s_dot_P)
// to the fixed position s_P + delta_s, within one segment. The velocity at the far end follows from the
// acceleration, s_dot_Q^2 = s_dot_P^2 + 2 * s_ddot * delta_s, so with the far end's geometry fixed each
// joint's bound there is linear in s_ddot, and the intersection over both ends is a single interval. Joints
// are skipped where their |q'| is below epsilon, as in compute_acceleration_bounds_unchecked. Returns
// nothing when no acceleration is valid at both ends.
std::optional<trajectory::acceleration_bounds> compute_step_acceleration_interval(const xvector<>& q_prime_p,
                                                                                  const xvector<>& q_double_prime_p,
                                                                                  arc_velocity s_dot_p,
                                                                                  const xvector<>& q_prime_q,
                                                                                  const xvector<>& q_double_prime_q,
                                                                                  arc_length delta_s,
                                                                                  const xvector<>& q_ddot_max,
                                                                                  class epsilon epsilon) {
    const auto at_p = compute_acceleration_bounds_unchecked(q_prime_p, q_double_prime_p, s_dot_p, q_ddot_max, epsilon);
    double low = static_cast<double>(at_p.s_ddot_min);
    double high = static_cast<double>(at_p.s_ddot_max);

    const double v2 = static_cast<double>(s_dot_p) * static_cast<double>(s_dot_p);
    const double ds = static_cast<double>(delta_s);

    // The far end must be reached: s_dot_Q^2 >= 0.
    if (ds > 0.0) {
        low = std::max(low, -v2 / (2.0 * ds));
    } else if (ds < 0.0) {
        high = std::min(high, v2 / (-2.0 * ds));
    }

    // At the far end, joint i requires L0 <= s_ddot * k <= U0, with k = 1 + 2 ds q''/q' carrying the
    // dependence of the centripetal term on s_ddot through s_dot_Q^2.
    for (size_t i = 0; i < q_prime_q.size(); ++i) {
        const double qp = q_prime_q(i);
        if (std::abs(qp) < epsilon) {
            continue;
        }
        const double qpp = q_double_prime_q(i);
        const double k = 1.0 + (2.0 * ds * qpp / qp);
        const double upper0 = (q_ddot_max(i) / std::abs(qp)) - (qpp * v2 / qp);
        const double lower0 = (-q_ddot_max(i) / std::abs(qp)) - (qpp * v2 / qp);
        if (k > 0.0) {
            low = std::max(low, lower0 / k);
            high = std::min(high, upper0 / k);
        } else if (k < 0.0) {
            low = std::max(low, upper0 / k);
            high = std::min(high, lower0 / k);
        } else if (lower0 > 0.0 || upper0 < 0.0) {
            return std::nullopt;
        }
    }

    if (low > high) {
        return std::nullopt;
    }
    return trajectory::acceleration_bounds{arc_acceleration{low}, arc_acceleration{high}};
}

// The velocity reached at the far end of a step at constant path acceleration over delta_s.
arc_velocity velocity_after_step(arc_velocity s_dot_p, arc_acceleration s_ddot, arc_length delta_s) {
    const double v2 =
        static_cast<double>(s_dot_p) * static_cast<double>(s_dot_p) + 2.0 * static_cast<double>(s_ddot) * static_cast<double>(delta_s);
    return arc_velocity{std::sqrt(std::max(0.0, v2))};
}

// XXEXPERIMENT begin: TRAJEX_AFFINE=1 uses the interval in both passes. TRAJEX_STEP_STATS names a file the
// backward agreement counts are appended to at exit.
struct xx_affine_stats {
    const char* affine_mode = std::getenv("TRAJEX_AFFINE");
    bool affine_forward = affine_mode && std::string{affine_mode}.find('f') != std::string::npos;
    bool affine_backward = affine_mode && std::string{affine_mode}.find('b') != std::string::npos;
    std::size_t backward = 0, both_feasible = 0, agree = 0, only_solve = 0, only_interval = 0, neither = 0;
    double max_rel_diff = 0.0;
    std::size_t forward = 0, forward_lowered = 0, forward_empty = 0;
    ~xx_affine_stats() {
        const char* path = std::getenv("TRAJEX_STEP_STATS");
        std::FILE* f = path ? std::fopen(path, "a") : nullptr;
        if (!f) {
            return;
        }
        std::fprintf(f,
                     "backward=%zu both_feasible=%zu agree=%zu only_solve=%zu only_interval=%zu neither=%zu max_rel_diff=%g "
                     "forward=%zu forward_lowered=%zu forward_empty=%zu\n",
                     backward,
                     both_feasible,
                     agree,
                     only_solve,
                     only_interval,
                     neither,
                     max_rel_diff,
                     forward,
                     forward_lowered,
                     forward_empty);
        std::fclose(f);
    }
};
xx_affine_stats& xx_affine() {
    static xx_affine_stats s;
    return s;
}
// XXEXPERIMENT end

// Computes the feasible range of path acceleration (s_ddot) given current path velocity (s_dot)
// and joint acceleration limits. Throws if the bounds are infeasible (above the limit curve).
// See Kunz & Stilman equations 22-23.
trajectory::acceleration_bounds compute_acceleration_bounds(
    const xvector<>& q_prime, const xvector<>& q_double_prime, arc_velocity s_dot, const xvector<>& q_ddot_max, class epsilon epsilon) {
    auto [s_ddot_min, s_ddot_max] = compute_acceleration_bounds_unchecked(q_prime, q_double_prime, s_dot, q_ddot_max, epsilon);

    if (epsilon.wrap(s_ddot_min) > epsilon.wrap(s_ddot_max)) [[unlikely]] {
        throw std::runtime_error{"TOTG algorithm error: acceleration bounds are infeasible"};
    }

    // Handle degenerate case where bounds are nearly equal (singularity/zero-acceleration point).
    if (epsilon.wrap(s_ddot_max) == epsilon.wrap(s_ddot_min)) {
        s_ddot_min = s_ddot_max = std::min(s_ddot_min, s_ddot_max);
    }
    assert(s_ddot_min <= s_ddot_max);

    return {s_ddot_min, s_ddot_max};
}

// The slope d/ds of the joint velocity limit curve in the phase plane (Kunz & Stilman Eq. 37), which
// Algorithm Step 3 uses to decide whether we can leave the curve or must search for switching
// points. The limiting joint is the one compute_joint_velocity_limit found where the curve was
// evaluated.
//
// The slope is d/ds of the limiting joint's term, q_dot_max(k) / |q'(k)|, which is
// -q_dot_max(k) q''(k) / (q'(k) |q'(k)|). The limiting joint always has q'(k) != 0 (see
// compute_joint_velocity_limit), so the division is always defined. Where |q'(k)| is small the
// slope is large, because the curve really is steep there.
//
// TODO: Where two joints' terms tie for the minimum and their slopes differ, the curve has a kink
// there and no single slope. The tie goes to the lower-numbered joint, so we return that joint's
// slope whichever side of the kink the caller is leaving toward. Exact ties are not rare. If a
// straight segment moves two joints with equal limits by the same amount, their terms tie along its
// whole length. Their slopes diverge where an arc begins, which integration will need to handle,
// likely by way of one-sided slopes over the tied terms.
phase_plane_slope compute_joint_velocity_limit_slope(const limiting_joint& limiting, const xvector<>& q_dot_max) {
    const double numerator = -q_dot_max(limiting.index) * limiting.q_double_prime;
    const double denominator = limiting.q_prime * std::abs(limiting.q_prime);
    return phase_plane_slope{numerator / denominator};
}

// The slope of the velocity limit curve where `curves` was evaluated: the joint curve's (Eq. 37)
// where it is the active one, the TCP curve's (`Extension 1`, see README.md) where the TCP limit is
// the binding constraint.
phase_plane_slope compute_velocity_limit_slope(const limit_curves& curves, const trajectory::options& opt) {
    // Joint active (TCP not binding, including the singular tcp = +inf case): the joint curve has
    // a closed-form slope the code can evaluate; use it. The comparison is exact, not
    // epsilon-wrapped: near a joint/TCP crossing the two curves sit within epsilon of each other
    // while their slopes can differ arbitrarily, and following the non-active curve's slope there
    // drives the integrator off the combined curve. Ties go to the joint curve, matching the
    // std::min() that produced the combined value, so the value and the slope never come from
    // different curves at exact equality. Without a TCP limit, tcp is +inf and this always holds.
    if (curves.joint <= curves.tcp) {
        return compute_joint_velocity_limit_slope(curves.limiting, opt.max_velocity);
    }

    // We only get here when the TCP limit is below the joint limit, because the joint limit is never
    // NaN: compute_joint_velocity_limit takes its minimum with a strict comparison, which a NaN
    // candidate always loses. That makes the TCP limit finite, and compute_limit_curves only
    // produces a finite TCP limit when one is configured, together with the ratio it came from. The
    // assertion guards that reasoning against a later change.
    assert(opt.tcp.has_value() && curves.tcp_ratio.has_value());
    const auto& r = curves.tcp_ratio;

    // The TCP moves at g * s_dot, where g is the ratio the evaluator reported in r->value, so
    // holding the TCP to max_linear_speed holds s_dot to max_linear_speed / g. That quotient is the
    // TCP limit curve, and its slope is the quotient's derivative with respect to arc length.
    // max_linear_speed does not vary along the path, so of the quotient rule's two terms only the
    // one in dg/ds survives, which the evaluator reported in r->arc_length_derivative. It carries a
    // minus sign because the curve falls where g rises.
    const auto slope = -opt.tcp->max_linear_speed * r->arc_length_derivative / (r->value * r->value);

    if (!std::isfinite(slope)) {
        throw std::runtime_error{
            "compute_velocity_limit_slope: non-finite TCP limit-curve slope (evaluator "
            "returned value " +
            std::to_string(r->value) + ", arc_length_derivative " + std::to_string(r->arc_length_derivative) +
            " where the TCP limit is the lower one)"};
    }
    return phase_plane_slope{slope};
}

struct eq40_result {
    phase_plane_slope delta;
    arc_velocity s_dot_max_vel;
};

// Try to evaluate Eq. 40 delta:
//   Delta(s) = s_ddot_min(s, s_dot_max_vel(s)) / s_dot_max_vel(s) - d/ds s_dot_max_vel(s)
// Returns std::nullopt when Eq. 40 is not evaluable at this geometry (degenerate
// velocity limit or singular derivative).
//
// Delta is evaluated even where the acceleration limit curve lies below the velocity limit curve,
// so the acceleration bounds are computed unchecked: above the acceleration curve they are inverted.
// The trapped stretch that precedes a velocity escape can lie partly or wholly beneath the
// acceleration curve, and treating it as a gap loses the positive side of the sign change. A
// switching point found above the acceleration curve is unreachable and is rejected by the caller.
[[nodiscard]] std::optional<eq40_result> try_compute_eq40_delta(const path::cursor& cursor, const trajectory::options& opt) {
    const auto q_prime = cursor.tangent();
    const auto q_double_prime = cursor.curvature();

    const auto curves = compute_limit_curves(cursor, opt);
    const auto s_dot_max_vel = curves.s_dot_max_vel;

    if (s_dot_max_vel == arc_velocity{0.0}) {
        return std::nullopt;
    }

    const auto curve_slope = compute_velocity_limit_slope(curves, opt);
    const auto accel_bounds =
        compute_acceleration_bounds_unchecked(q_prime, q_double_prime, s_dot_max_vel, opt.max_acceleration, opt.epsilon);

    const auto trajectory_slope = accel_bounds.s_ddot_min / s_dot_max_vel;
    return eq40_result{.delta = trajectory_slope - curve_slope, .s_dot_max_vel = s_dot_max_vel};
}

// Performs a single Euler integration step in phase plane (s, s_dot).
// Given current position, velocity, and applied acceleration, computes the next state.
// Uses constant acceleration kinematic equations: v_new = v + a*dt, s_new = s + v*dt + 0.5*a*dt^2.
// This is direction-agnostic - caller determines whether dt is positive (forward) or negative (backward).
trajectory::phase_point euler_step(
    arc_length s, arc_velocity s_dot, arc_acceleration s_ddot, trajectory::seconds dt, class epsilon epsilon) {
    auto s_dot_new = s_dot + (s_ddot * dt);
    auto s_new = s + (s_dot * dt) + (0.5 * s_ddot * dt * dt);

    // A step long enough to carry s_dot through zero ends where s_dot reaches zero instead. The
    // distance covered is the mean velocity over the shortened step, so the result is still
    // consistent with constant acceleration, which is what callers assume when they recover dt
    // and s_ddot from the endpoints.
    if (s_dot_new < arc_velocity{0.0}) [[unlikely]] {
        s_new = s + (midpoint(s_dot, arc_velocity{0.0}) * (-s_dot / s_ddot));
        s_dot_new = arc_velocity{0.0};
    }

    if (epsilon.wrap(s_new) == epsilon.wrap(s)) [[unlikely]] {
        if (epsilon.wrap(s_dot_new) == epsilon.wrap(s_dot)) [[unlikely]] {
            throw std::runtime_error{"Euler step will not make sufficient progress in the phase plane"};
        }
    }

    return {s_new, s_dot_new};
}

auto euler_step(trajectory::phase_point where, arc_acceleration s_ddot, trajectory::seconds dt, class epsilon epsilon) {
    return euler_step(where.s, where.s_dot, s_ddot, dt, epsilon);
}

// Returns the point at arc length `target` on the constant acceleration step through `start` and
// `end`, interpolating or extrapolating along it. Under constant acceleration it is s_dot squared,
// not s_dot, that is linear in s, so interpolating the square keeps every point on the same step. A
// target past the point where s_dot reaches zero is not on the step at all, and that is an error.
trajectory::phase_point point_on_step(trajectory::phase_point start, trajectory::phase_point end, arc_length target) {
    const auto start_s_dot = static_cast<double>(start.s_dot);
    const auto end_s_dot = static_cast<double>(end.s_dot);
    const auto interpolated = std::lerp(start_s_dot * start_s_dot, end_s_dot * end_s_dot, (target - start.s) / (end.s - start.s));
    if (interpolated < 0.0) [[unlikely]] {
        std::ostringstream message;
        message << std::setprecision(17) << "TOTG algorithm error: the constant acceleration step from (s=" << start.s
                << ", s_dot=" << start.s_dot << ") to (s=" << end.s << ", s_dot=" << end.s_dot << ") does not reach s=" << target
                << ": s_dot reaches zero before that point";
        throw std::runtime_error{message.str()};
    }
    return {target, arc_velocity{std::sqrt(interpolated)}};
}

// Validates if a segment boundary is a valid acceleration switching point per
// Kunz & Stilman equations 38 and 39, along with `Correction 3` to get the dots
// in the right places, and `Correction 4` (dividing by s_dot) to obtain dimensional
// consistency.
//
// A boundary is valid if the phase trajectory slopes on both sides bracket the acceleration
// limit curve slope change across the discontinuity, and the switching velocity is within
// the velocity limit.
// Searches for an acceleration switching point along segment boundaries.
//
// When forward integration hits the acceleration limit curve, we must find a point where
// backward integration can begin. This occurs at curvature discontinuities (segment boundaries)
// where the acceleration limit curve has a discontinuous change.
//
// At each segment boundary, we:
// 1. Sample geometry from both adjacent segments at the exact boundary arc length
// 2. Compute acceleration limit curve on both sides to find the switching velocity (minimum of the two)
// 3. Validate that this boundary satisfies the switching point conditions
//
// Returns the first valid switching point found, or the end of the trajectory if none is found.
//
// Takes path::cursor by value (cheap copy) to seed forward search from current position.
std::optional<switching_point> find_acceleration_switching_point(path::cursor cursor,
                                                                 arc_length max_search_hint,
                                                                 const trajectory::options& opt) {
    // Walk forward through segments, checking interior extrema first, then boundaries

    // Note: We search for VII-A Case 2 before Case 1 because Case 1 occurs when we switch between a circular segment
    // and a straight line segment while Case 2 manifests on the interior/boundaries of a circular segment. Therefore if there exists a
    // Case 2 switching point it will be fulfilled before Case 1 and the earlier switching point is the one we wish to use.
    while (true) {
        auto current_segment = *cursor;

        // Examine the current segment for switching points where the path velocity limit curve, s_dot_max_acc(s),
        // is continuous, but not differentiable, per VII-A Case 2 in the paper (Kunz & Stilman equation 39). These
        // switching points occur on the interior of circular segments for joint extrema where f'_i(s) = 0.
        if (current_segment.is<path::segment::circular>()) {
            auto extremal_switching_point = [&]() -> std::optional<switching_point> {
                // When a joint reaches a local extremum inside a circular arc (f'_i(s) = 0 while the path
                // keeps curving), the acceleration limit curve becomes continuous but non-differentiable,
                // which is a potential switching point (equation 39, Section VII-A case 2). The path
                // reports where each joint is extremal, and a blend arc has at most one extremum per joint.
                //
                // There may be more than one candidate. We gather them, sort them by s, and filter them in
                // order; the first to pass is the switching point.
                std::vector<arc_length> candidate_extrema;
                candidate_extrema.reserve(cursor.path().dof());

                // The path reports each joint's root on the arc's circle, which may fall off the arc. A
                // root before the cursor, including any before the arc starts, has already been passed. A
                // root past the arc's end by no more than a few ULPs of angle is taken to be at the end,
                // because this search needs the extrema at the boundary it is about to cross, and a
                // reversal blended into two adjacent arcs puts them there. On a circle, arc length times
                // curvature is angle, and the curvature's magnitude is the same everywhere on it.
                //
                // TODO(RSDK-12850): The root arrives as an arc length, and converting it back to an angle
                // carries the rounding of that arc length, about ULP(s) * curvature / 2. That exceeds the
                // allowance below once s * curvature is past about 8 (ten metres of path and a radius
                // under 1.25, say), and a root exactly at such an arc's end is dropped rather than snapped.
                // When the boundary rule replaces this snap, compare in ULPs of the end instead, or take
                // the overshoot in theta before converting.
                constexpr std::size_t k_end_rounding_ulps = 4;
                const auto end = current_segment.end();
                const auto curvature_magnitude = xt::norm_l2(current_segment.curvature(cursor.position()))();
                for (size_t i = 0; i < cursor.path().dof(); ++i) {
                    const auto s_global = current_segment.coordinate_extremum(i);

                    // Strict < avoids re-checking if cursor is exactly at this extremum
                    if (!s_global || *s_global < cursor.position()) {
                        continue;
                    }

                    if (*s_global <= end) {
                        candidate_extrema.push_back(*s_global);
                        continue;
                    }

                    const auto angle_past_end = static_cast<double>(*s_global - end) * curvature_magnitude;
                    if (angle_past_end <= k_end_rounding_ulps * std::numeric_limits<double>::epsilon()) {
                        candidate_extrema.push_back(end);
                    }
                }

                // The above loop extracts candidate extrema in joint order, but we need to process them in `s`
                // order so we can find the first local minimum.
                std::ranges::sort(candidate_extrema);

                // If we found an extremum, validate it as a switching point
                for (const auto& candidate_extremum : candidate_extrema) {
                    // Query geometry at the extremum
                    const auto q_prime = current_segment.tangent(candidate_extremum);
                    const auto q_double_prime = current_segment.curvature(candidate_extremum);

                    // Compute acceleration limit curve at extremum
                    const auto curves =
                        compute_limit_curves(current_segment.configuration(candidate_extremum), q_prime, q_double_prime, opt);
                    const auto s_dot_max_acc = curves.s_dot_max_acc;
                    const auto s_dot_max_vel = curves.s_dot_max_vel;

                    // If this switching point is infeasible with respect to the velocity limit curve,
                    // reject it.
                    if (opt.epsilon.wrap(s_dot_max_vel) < opt.epsilon.wrap(s_dot_max_acc)) {
                        continue;
                    }

                    // Validate: acceleration limit curve must have local minimum (derivative changes negative to positive)
                    // Sample slightly before and after the extremum.

                    // TODO(RSDK-12850): Replace numerical derivative check with analytical derivative computation.
                    // For circular segments, we can derive the exact formula for d/ds s_dot_max_acc(s) from
                    // equations 29-31 in the paper. The current epsilon-offset approach works but is less
                    // accurate and has epsilon dependency. An analytical solution would be more robust and
                    // faster (no need for 4 extra geometry queries + limit calculations per extremum).

                    // `Divergent Behavior 5`: C-C adjacency requires cross-boundary sampling when the
                    // limit curve is continuous across the boundary. Check continuity before sampling.
                    auto before_candidate = std::max(arc_length{0.0}, candidate_extremum - arc_length{opt.epsilon});
                    auto before_candidate_segment = current_segment;
                    if (before_candidate < current_segment.start()) {
                        if (auto base = path::cursor{cursor}.seek(candidate_extremum).base(); base != cursor.path().begin()) {
                            // Get the segment prior
                            auto prior_segment = *--base;

                            // Can't cross more than one segment, so clamp to the beginning of the prior segment.
                            before_candidate = std::max(before_candidate, prior_segment.start());

                            // Evaluate the limit curve at the end of the prior segment
                            const auto q_prime_end_prior = prior_segment.tangent(prior_segment.end());
                            const auto q_double_prime_end_prior = prior_segment.curvature(prior_segment.end());

                            // Compute acceleration limit curve at end of the prior segment
                            const auto s_dot_max_acc_end_prior =
                                compute_acceleration_limit(q_prime_end_prior, q_double_prime_end_prior, opt.max_acceleration);

                            // Evaluate the limit curve at the beginning of the current segment
                            const auto q_prime_begin_current = current_segment.tangent(current_segment.start());
                            const auto q_double_prime_begin_current = current_segment.curvature(current_segment.start());

                            // Compute acceleration limit curve at beginning of current segment
                            const auto s_dot_max_acc_begin_current =
                                compute_acceleration_limit(q_prime_begin_current, q_double_prime_begin_current, opt.max_acceleration);

                            // Check if we have continuity into the prior segment. If so, we can cross the boundary. Otherwise, we're
                            // stuck in this segment.
                            if (opt.epsilon.wrap(s_dot_max_acc_end_prior) == opt.epsilon.wrap(s_dot_max_acc_begin_current)) {
                                before_candidate_segment = prior_segment;
                            }
                        }
                    }

                    // Whatever segment we ended up in, we can't go earlier than its start.
                    before_candidate = std::max(before_candidate, before_candidate_segment.start());

                    auto after_candidate = std::min(cursor.path().length(), candidate_extremum + arc_length{opt.epsilon});
                    auto after_candidate_segment = current_segment;
                    if (after_candidate > current_segment.end()) {
                        // Need to be a little more careful in this case. The one liner we used above for the moving backward
                        // case doesn't work when moving forward, because if the candidate is at the boundary, we will move to the next
                        // segment.
                        auto base = path::cursor{cursor}.seek(candidate_extremum).base();
                        if (base == cursor.base()) {
                            ++base;
                        }
                        if (base != cursor.path().end()) {
                            auto next_segment = *base;

                            // Can't cross more than one segment, so clamp to the end of the next segment.
                            after_candidate = std::min(after_candidate, next_segment.end());

                            // Evaluate the limit curve at the end of the current segment
                            const auto q_prime_end_current = current_segment.tangent(current_segment.end());
                            const auto q_double_prime_end_current = current_segment.curvature(current_segment.end());

                            // Compute acceleration limit curve at end of current segment
                            const auto s_dot_max_acc_end_current =
                                compute_acceleration_limit(q_prime_end_current, q_double_prime_end_current, opt.max_acceleration);

                            // Evaluate the limit curve at the beginning of the next segment
                            const auto q_prime_start_next = next_segment.tangent(next_segment.start());
                            const auto q_double_prime_start_next = next_segment.curvature(next_segment.start());

                            // Compute acceleration limit curve at beginning of next segment
                            const auto s_dot_max_acc_start_next =
                                compute_acceleration_limit(q_prime_start_next, q_double_prime_start_next, opt.max_acceleration);

                            // Check if we have continuity into the next segment. If so, we can cross the boundary. Otherwise, we're
                            // stuck in this segment.
                            if (opt.epsilon.wrap(s_dot_max_acc_end_current) == opt.epsilon.wrap(s_dot_max_acc_start_next)) {
                                after_candidate_segment = next_segment;
                            }
                        }
                    }

                    // Whatever segment we ended up in, we can't go later than its end.
                    after_candidate = std::min(after_candidate, after_candidate_segment.end());

                    // Bail if we couldn't get clean epsilon separation on either side -- no meaningful
                    // slope estimate is possible.
                    const auto half_epsilon = opt.epsilon * 0.5;
                    if (half_epsilon.wrap(before_candidate) == half_epsilon.wrap(candidate_extremum) ||
                        half_epsilon.wrap(candidate_extremum) == half_epsilon.wrap(after_candidate)) {
                        continue;
                    }

                    const auto q_prime_before = before_candidate_segment.tangent(before_candidate);
                    const auto q_double_prime_before = before_candidate_segment.curvature(before_candidate);
                    const auto s_dot_before = compute_acceleration_limit(q_prime_before, q_double_prime_before, opt.max_acceleration);

                    const auto q_prime_after = after_candidate_segment.tangent(after_candidate);
                    const auto q_double_prime_after = after_candidate_segment.curvature(after_candidate);
                    const auto s_dot_after = compute_acceleration_limit(q_prime_after, q_double_prime_after, opt.max_acceleration);

                    // Check if curve has local minimum (decreasing before, increasing after)
                    const bool is_local_minimum = (s_dot_before > s_dot_max_acc) && (s_dot_after > s_dot_max_acc);

                    if (is_local_minimum) {
                        // Valid continuous-nondifferentiable switching point (Section VII-A case 2).
                        // Backward integration starts from this point with zero acceleration, since applying
                        // any non-zero acceleration would move off the non-differentiable cusp. The switching
                        // velocity is the value of the limit curve at this point.
                        return std::make_optional<switching_point>({.point = {.s = candidate_extremum, .s_dot = s_dot_max_acc},
                                                                    .kind = trajectory::switching_point_kind::k_nondifferentiable_extremum,
                                                                    .forward_accel = arc_acceleration{0.0},
                                                                    .backward_accel = arc_acceleration{0.0}});
                    }
                }

                // No switching point found in this segment.
                return std::optional<switching_point>{};
            }();

            // If we found a valid extremum switching point, return it
            if (extremal_switching_point) {
                return extremal_switching_point;
            }
        }

        // Examine the transition from a circular segment into a straight line segment where
        // the path velocity limit curve is discontinuous if and only if the path curvature
        // VII-A Case 1 : f''(s), is discontinuous, per Kunz & Stilman equation 38, with `Correction 4`.

        const auto boundary = current_segment.end();

        // Stop past the hint, but never attempt to compare past the path end (there is no
        // subsequent segment to compare against). The hint is inclusive: a switching point at
        // exactly max_search_hint is examined.
        if (boundary >= cursor.path().length() || boundary > max_search_hint) {
            break;
        }

        // Sample geometry BEFORE we cross the boundary
        const auto q_prime_before = current_segment.tangent(boundary);
        const auto q_double_prime_before = current_segment.curvature(boundary);

        // Compute s_dot_max_acc on both sides
        const auto curves_before =
            compute_limit_curves(current_segment.configuration(boundary), q_prime_before, q_double_prime_before, opt);
        const auto s_dot_max_acc_before = curves_before.s_dot_max_acc;
        const auto s_dot_max_vel_before = curves_before.s_dot_max_vel;

        // Move cursor to next segment
        cursor.seek(boundary);
        auto segment_after = *cursor;

        // Sample geometry AFTER we cross the boundary
        const auto q_prime_after = segment_after.tangent(boundary);
        const auto q_double_prime_after = segment_after.curvature(boundary);

        const auto curves_after = compute_limit_curves(segment_after.configuration(boundary), q_prime_after, q_double_prime_after, opt);
        const auto s_dot_max_acc_after = curves_after.s_dot_max_acc;
        const auto s_dot_max_vel_after = curves_after.s_dot_max_vel;

        // All computation happens at the smaller one
        const auto s_dot_max_acc_switching_min = std::min(s_dot_max_acc_before, s_dot_max_acc_after);

        // Apply Kunz & Stilman equation 38
        // A discontinuity of s_dot_max_acc(s) is a switching point if and only if:
        //  - Case A: [s_dot_max_acc(s-) < s_dot_max_acc(s+) and (s_ddot_max(s-, s_dot_max_acc(s-))/s_dot_max_acc(s-)) >= d/ds
        //  s_dot_max_acc(s-)]
        //  - Case B: [s_dot_max_acc(s-) > s_dot_max_acc(s+) and (s_ddot_max(s+, s_dot_max_acc(s+))/s_dot_max_acc(s+)) <= d/ds
        //  s_dot_max_acc(s+)]

        bool is_switching_point = false;
        switching_point sp{.point = {.s = boundary, .s_dot = s_dot_max_acc_switching_min},
                           .kind = trajectory::switching_point_kind::k_discontinuous_curvature};

        if (s_dot_max_acc_after > s_dot_max_acc_before) {
            // Case A: Positive step (limit increases)
            const auto before_boundary = std::max(boundary - arc_length{opt.epsilon}, current_segment.start());
            const auto actual_step_left = boundary - before_boundary;
            if (actual_step_left < opt.epsilon * 0.5) {
                continue;
            }
            const auto q_prime_bb = current_segment.tangent(before_boundary);
            const auto q_double_prime_bb = current_segment.curvature(before_boundary);

            const auto s_dot_max_acc_bb = compute_acceleration_limit(q_prime_bb, q_double_prime_bb, opt.max_acceleration);
            // This is d/ds s_dot_max_acc(s-)
            const auto slope_left = (s_dot_max_acc_before - s_dot_max_acc_bb) / actual_step_left;

            // Evaluate s_ddot_min at (s-, s_dot_max_acc(s-))
            //
            // NOTE: `Correction 7`: For this to be a sink, ALL feasible accelerations lead into the
            // infeasible region, so we check against the MIN, not the max.

            const auto [s_ddot_min_bb, s_ddot_max_bb] =
                compute_acceleration_bounds(q_prime_bb, q_double_prime_bb, s_dot_max_acc_bb, opt.max_acceleration, opt.epsilon);

            const auto phase_slope_left = s_ddot_min_bb / s_dot_max_acc_bb;
            is_switching_point = phase_slope_left >= slope_left;

            // TODO(RSDK-12981): This mandate is empirically not required for the step-UP case --
            // dropping it leaves all tests passing. We retain it for symmetry with Case B (where
            // the corresponding mandate IS load-bearing) until we understand the asymmetry and
            // can remove both.
            sp.forward_accel = s_ddot_max_bb;

        } else if (s_dot_max_acc_after < s_dot_max_acc_before) {
            // Case B: Negative step (limit decreases)
            // Compute limit curve slopes using numerical approximation
            // TODO(RSDK-12850): Investigate computing numerical derivatives versus epsilon
            // TODO(RSDK-12851): Decide if it is safe to move onto the next switching point
            const auto after_boundary = std::min(boundary + arc_length{opt.epsilon}, segment_after.end());
            const auto actual_step_right = after_boundary - boundary;
            if (actual_step_right < opt.epsilon * 0.5) {
                continue;
            }
            const auto q_prime_ab = segment_after.tangent(after_boundary);
            const auto q_double_prime_ab = segment_after.curvature(after_boundary);
            const auto s_dot_max_acc_ab = compute_acceleration_limit(q_prime_ab, q_double_prime_ab, opt.max_acceleration);
            // This is d/ds s_dot_max_acc(s+)
            const auto slope_right = (s_dot_max_acc_ab - s_dot_max_acc_after) / actual_step_right;

            // Evaluate s_ddot_max at (s+, s_dot_max_acc(s+))
            const auto [_2, s_ddot_max_ab] =
                compute_acceleration_bounds(q_prime_ab, q_double_prime_ab, s_dot_max_acc_ab, opt.max_acceleration, opt.epsilon);

            const auto phase_slope_right = s_ddot_max_ab / s_dot_max_acc_ab;
            is_switching_point = phase_slope_right <= slope_right;

            // TODO(RSDK-12981): This mandate is currently load-bearing -- removing it causes
            // test failures, unlike the symmetric Case A mandate above which is removable. Both
            // are kept until we understand the asymmetry and can remove both.
            sp.forward_accel = s_ddot_max_ab;

        } else {
            // Should s_dot_max_acc_before and s_dot_max_acc_after be within epsilon of each other, then
            // there is no perceived discontinuity. Therefore, equation 38 cannot be fulfilled and we
            // proceed onwards.
            //
            // TODO: Should this actually be an epsilon wrapped comparison for equality first, before we look for step
            // up / step down?
            continue;
        }

        if (is_switching_point) {
            // Make sure we don't violate whichever side's velocity limit is constraining.
            const auto s_dot_max_vel_switching_min = std::min(s_dot_max_vel_before, s_dot_max_vel_after);

            // Only accept this as switching point if it is also feasible with respect to the velocity limits.
            if (opt.epsilon.wrap(s_dot_max_acc_switching_min) <= opt.epsilon.wrap(s_dot_max_vel_switching_min)) {
                return sp;
            }
        }
    }

    return std::nullopt;
}

// Selects between two optional switching points: returns the earlier one, or if at the same
// location (within epsilon), returns the one with lower velocity (more conservative). If only
// one is engaged, returns it. If neither is engaged, returns nullopt.
std::optional<switching_point> select_switching_point(const std::optional<switching_point>& sp1,
                                                      const std::optional<switching_point>& sp2,
                                                      class epsilon epsilon) {
    if (!sp1) {
        return sp2;
    }
    if (!sp2) {
        return sp1;
    }

    if (epsilon.wrap(sp1->point.s) == epsilon.wrap(sp2->point.s)) {
        return (sp1->point.s_dot < sp2->point.s_dot) ? sp1 : sp2;
    }

    return (sp1->point.s < sp2->point.s) ? sp1 : sp2;
}

// Phase 1: Search segment boundaries for a discontinuous velocity-limit switching point
// (Kunz & Stilman equations 41-42) with correction 8 applied.
// A velocity switching point will never contain a forward acceleration value.
// More information found in the find_switching_point function.
std::optional<switching_point> find_discontinuous_velocity_switching_point(path::cursor cursor,
                                                                           arc_length max_search_hint,
                                                                           const trajectory::options& opt) {
    auto boundary_cursor = cursor;
    auto last_evaluated_boundary = arc_length{-std::numeric_limits<double>::infinity()};
    const auto path_length = cursor.path().length();
    while (boundary_cursor.position() <= max_search_hint && boundary_cursor.position() < path_length) {
        auto current_segment = *boundary_cursor;
        const auto boundary = current_segment.end();

        // Guard: if the boundary hasn't advanced past the last one we evaluated,
        // we're stuck on a zero-length segment. Break to avoid an infinite loop.
        // Also stop at the path end (no subsequent segment to compare) or past the hint.
        if (opt.epsilon.wrap(boundary) <= opt.epsilon.wrap(last_evaluated_boundary) ||
            opt.epsilon.wrap(boundary) >= opt.epsilon.wrap(path_length) || opt.epsilon.wrap(boundary) > opt.epsilon.wrap(max_search_hint)) {
            break;
        }

        // Only check boundaries ahead of our starting position
        if (opt.epsilon.wrap(boundary) <= opt.epsilon.wrap(cursor.position())) {
            boundary_cursor.seek(boundary);
            continue;
        }

        last_evaluated_boundary = boundary;

        // Sample geometry from segment ending at boundary
        const auto q_prime_before = current_segment.tangent(boundary);

        // Advance cursor to boundary (moves to next segment)
        boundary_cursor.seek(boundary);
        auto segment_after = *boundary_cursor;

        // Sample geometry from segment starting at boundary
        const auto q_prime_after = segment_after.tangent(boundary);

        // `Divergent Behavior 4`: If there is a tangent discontinuity, we must emit a switching point
        // at s_dot = 0 because we must transition through zero velocity. The paper assumes all
        // boundaries are C1-continuous; we enforce this explicitly.
        const auto dot = xt::sum(q_prime_before * q_prime_after);
        if (opt.epsilon.wrap(dot()) != opt.epsilon.wrap(1.0)) {
            return switching_point::tangent_discontinuity(boundary);
        }

        const auto q_double_prime_before = current_segment.curvature(boundary);
        const auto q_double_prime_after = segment_after.curvature(boundary);

        // Compute velocity limits on both sides. The configuration is continuous across the
        // boundary (same physical point); only the tangent/curvature differ side-to-side, so a
        // single boundary configuration feeds the TCP term on both sides.
        const auto boundary_q = cursor.path().configuration(boundary);
        const auto before = compute_limit_curves(boundary_q, q_prime_before, q_double_prime_before, opt);
        const auto s_dot_max_accel_before = before.s_dot_max_acc;
        const auto s_dot_max_vel_before = before.s_dot_max_vel;

        const auto after = compute_limit_curves(boundary_q, q_prime_after, q_double_prime_after, opt);
        const auto s_dot_max_accel_after = after.s_dot_max_acc;
        const auto s_dot_max_vel_after = after.s_dot_max_vel;

        // Conditions 41 and 42 are evaluated at s_dot_max_vel, but if s_dot_max_accel <= s_dot_max_vel
        // at this boundary, backward integration starting at s_dot_max_vel would immediately exceed
        // the acceleration limit curve -- this is not a valid velocity-type switching point candidate.
        // Calling compute_acceleration_bounds at s_dot_max_vel in that case also produces nonsense
        // since the centripetal term already exceeds the acceleration budget at that velocity.
        if (opt.epsilon.wrap(s_dot_max_accel_before) <= opt.epsilon.wrap(s_dot_max_vel_before) ||
            opt.epsilon.wrap(s_dot_max_accel_after) <= opt.epsilon.wrap(s_dot_max_vel_after)) {
            continue;
        }

        // Evaluate condition 41 (before-side only) first to avoid computing after-side
        // derivatives and acceleration bounds when the before-side already disqualifies.
        const auto curve_slope_before = compute_velocity_limit_slope(before, opt);
        const auto accel_before =
            compute_acceleration_bounds(q_prime_before, q_double_prime_before, s_dot_max_vel_before, opt.max_acceleration, opt.epsilon);
        const auto trajectory_slope_before = accel_before.s_ddot_min / s_dot_max_vel_before;
        const bool condition_41 = trajectory_slope_before >= curve_slope_before;
        if (!condition_41) {
            continue;
        }

        // Condition 41 passed -- now evaluate condition 42 (after-side).
        const auto curve_slope_after = compute_velocity_limit_slope(after, opt);
        const auto accel_after =
            compute_acceleration_bounds(q_prime_after, q_double_prime_after, s_dot_max_vel_after, opt.max_acceleration, opt.epsilon);
        const auto trajectory_slope_after = accel_after.s_ddot_min / s_dot_max_vel_after;
        const bool condition_42 = trajectory_slope_after <= curve_slope_after;

        if (!condition_42) {
            continue;
        }

        // Valid discontinuous switching point found.
        // Switching velocity is the minimum of velocity limits on both sides.
        const auto s_dot_max_vel_switching_min = std::min(s_dot_max_vel_before, s_dot_max_vel_after);
        const auto s_dot_max_accel_switching_min = std::min(s_dot_max_accel_before, s_dot_max_accel_after);

        // Only accept the velocity switching point if it is feasible with respect to the acceleration
        // limit curve.
        if (opt.epsilon.wrap(s_dot_max_accel_switching_min) >= opt.epsilon.wrap(s_dot_max_vel_switching_min)) {
            return switching_point{
                .point = {.s = boundary, .s_dot = s_dot_max_vel_switching_min},
                .kind = trajectory::switching_point_kind::k_discontinuous_velocity_limit,
            };
        }
    }

    return std::nullopt;
}

struct eq40_escape_bracket {
    arc_length before;
    arc_length after;
    phase_plane_slope after_delta;
    arc_velocity after_s_dot_max_vel;
};

// Phase 2: Coarse forward scan for an Eq. 40 sign bracket:
// previous/current Delta values on opposite sides of zero.
std::optional<eq40_escape_bracket> find_eq40_escape_bracket(path::cursor search_cursor,
                                                            arc_length search_position,
                                                            arc_length max_search_hint,
                                                            const trajectory::options& opt) {
    constexpr phase_plane_slope k_zero_delta{0.0};
    auto previous_position = search_position;
    bool has_previous_delta = false;
    phase_plane_slope previous_delta{0.0};
    search_cursor.seek(search_position);
    auto previous_segment = *search_cursor;
    auto previous_segment_end = previous_segment.end();

    while (search_cursor.position() <= max_search_hint && search_cursor.position() < search_cursor.path().length()) {
        const auto current_position = search_cursor.position();
        const auto result = try_compute_eq40_delta(search_cursor, opt);

        // Crossing a segment boundary invalidates the baseline only when the boundary is
        // discontinuous. The velocity limit is a function of the tangent alone, so a tangent
        // that is invariant across the boundary leaves the limit curve continuous and
        // both samples describing the same phase plane point. A sign change across such a
        // boundary is a real escape.
        const auto current_segment = *search_cursor;
        const auto current_segment_end = current_segment.end();
        if (current_segment_end != previous_segment_end) {
            // This cannot fire. The step at the bottom of the loop either falls more than two
            // epsilon short of the segment end, staying inside the segment, or is snapped exactly
            // onto it; the hint clamp only shortens it. Seeking to a segment's end yields the
            // segment that begins there, and the loop exits before evaluating the path's end.
            assert(current_segment.start() == previous_segment_end);
            const auto dot = xt::sum(previous_segment.tangent(previous_segment_end) * current_segment.tangent(previous_segment_end))();
            if (opt.epsilon.wrap(dot) != opt.epsilon.wrap(1.0)) {
                has_previous_delta = false;
            }
            previous_segment = current_segment;
            previous_segment_end = current_segment_end;
        }

        if (result.has_value()) {
            if (has_previous_delta) {
                const bool previous_positive = previous_delta > k_zero_delta;
                const bool current_nonpositive = result->delta <= k_zero_delta;
                if (previous_positive && current_nonpositive) {
                    return eq40_escape_bracket{.before = previous_position,
                                               .after = current_position,
                                               .after_delta = result->delta,
                                               .after_s_dot_max_vel = result->s_dot_max_vel};
                }
            }

            // When has_previous_delta is false (first evaluable point or after a non-evaluable gap),
            // we only record the value as a baseline. A non-positive Delta here means escape is already
            // possible, but the algorithm requires a sign *transition* (Delta > 0 -> Delta <= 0) to identify
            // the switching point where the trajectory first becomes able to leave the velocity curve.
            previous_delta = result->delta;
            has_previous_delta = true;
        } else {
            has_previous_delta = false;
        }

        previous_position = current_position;

        // Advance cursor by step size.
        //
        // NOTE: The use of `opt.delta` here is definitely cheating: it is a duration,
        // not a distance. However, `opt.delta` is configurable and works as a practical
        // starting point for now.
        //
        // Clamp and quantize to the segment end exactly as forward integration does: a step that
        // would reach or pass the end, or fall short of it by less than two epsilon, lands on it.
        // Stopping at every boundary means no segment is ever stepped over, so a sign change across
        // a short segment cannot hide inside a stride.
        auto next_position = current_position + arc_length{opt.delta.count()};
        if (const auto double_epsilon = opt.epsilon * 2.0; double_epsilon.wrap(next_position) >= double_epsilon.wrap(current_segment_end)) {
            next_position = current_segment_end;
        }
        next_position = std::min(next_position, max_search_hint);
        if (next_position == current_position) {
            break;
        }
        search_cursor.seek(next_position);
    }

    return std::nullopt;
}

// Phase 3: Refine the coarse Eq. 40 bracket via bisection and accept only if
// delta converges to zero (within epsilon).
// A velocity switching point will never contain a forward acceleration value.
// More information found in the find_switching_point function.
std::optional<switching_point> refine_continuous_velocity_switching_point(path::cursor search_cursor,
                                                                          const eq40_escape_bracket& bracket,
                                                                          const trajectory::options& opt) {
    constexpr phase_plane_slope k_zero_delta{0.0};

    // If the coarse step already landed on the root, no bisection needed.
    if (opt.epsilon.wrap(bracket.after_delta) == opt.epsilon.wrap(k_zero_delta)) {
        return switching_point{
            .point = {.s = bracket.after, .s_dot = bracket.after_s_dot_max_vel},
            .kind = trajectory::switching_point_kind::k_velocity_escape,
        };
    }

    // TODO(RSDK-12767): Eliminate this hardcoded constant.
    constexpr int max_bisection_iterations = 100;
    auto positive_side = bracket.before;
    auto nonpositive_side = bracket.after;
    auto best_s_dot_max_vel = bracket.after_s_dot_max_vel;

    for (int iteration = 0; iteration < max_bisection_iterations; ++iteration) {
        // Positions converged -- the sign change is localized within epsilon.
        if (opt.epsilon.wrap(positive_side) == opt.epsilon.wrap(nonpositive_side)) {
            return switching_point{
                .point = {.s = nonpositive_side, .s_dot = best_s_dot_max_vel},
                .kind = trajectory::switching_point_kind::k_velocity_escape,
            };
        }

        const auto mid = midpoint(positive_side, nonpositive_side);
        search_cursor.seek(mid);
        const auto mid_result = try_compute_eq40_delta(search_cursor, opt);
        if (!mid_result.has_value()) {
            // Midpoint is non-evaluable (degenerate/singular). Contract from the
            // positive side to preserve the known Delta <= 0 endpoint and approach the root from
            // the trapped (Delta > 0) direction.
            positive_side = mid;
            continue;
        }

        // Found the root -- return immediately.
        if (mid_result->delta == k_zero_delta) {
            return switching_point{
                .point = {.s = mid, .s_dot = mid_result->s_dot_max_vel},
                .kind = trajectory::switching_point_kind::k_velocity_escape,
            };
        }

        if (mid_result->delta < k_zero_delta) {
            nonpositive_side = mid;
            best_s_dot_max_vel = mid_result->s_dot_max_vel;
        } else {
            positive_side = mid;
        }
    }

    // 100 iterations on a verified sign-change bracket yields 2^-100 precision
    // this path is effectively unreachable but kept as a defensive safety net.
    return std::nullopt;
}

// Phase 2+3: Coarse Eq. 40 bracket search + bisection refinement.
// Searches for the first valid continuous velocity-escape switching point in [cursor.position(), max_search_hint].
std::optional<switching_point> find_continuous_velocity_switching_point(path::cursor cursor,
                                                                        arc_length max_search_hint,
                                                                        const trajectory::options& opt) {
    // Delta is evaluated on the velocity curve even where the acceleration curve lies beneath it (see
    // `try_compute_eq40_delta`), so a refined switching point may be one the trajectory cannot reach.
    const auto below_acceleration_curve = [&](const switching_point& sp) {
        auto at = cursor;
        at.seek(sp.point.s);
        return opt.epsilon.wrap(sp.point.s_dot) <=
               opt.epsilon.wrap(compute_acceleration_limit(at.tangent(), at.curvature(), opt.max_acceleration));
    };

    auto search_position = cursor.position();
    while (search_position <= max_search_hint && search_position < cursor.path().length()) {
        const auto coarse_bracket = find_eq40_escape_bracket(cursor, search_position, max_search_hint, opt);
        if (!coarse_bracket.has_value()) {
            break;
        }

        const auto refined = refine_continuous_velocity_switching_point(cursor, *coarse_bracket, opt);
        if (refined.has_value() && below_acceleration_curve(*refined)) {
            return refined;
        }

        search_position = coarse_bracket->after;
    }

    return std::nullopt;
}

// Searches for a velocity switching point where escape from velocity curve becomes possible.
// Implements both continuous (Kunz & Stilman equation 40, with `Correction 5`) and discontinuous
// (Kunz & Stilman equations 41-42, with `Correction 6`) cases from Section VII-B.
//
// Returns the switching point on velocity curve, or nullopt if none found within the search limit.
// Takes path::cursor by value (cheap copy) to seed forward search from current position.
// A velocity switching point will never contain a forward acceleration value.
// More information found in the find_switching_point function.
std::optional<switching_point> find_velocity_switching_point(path::cursor cursor,
                                                             arc_length max_search_hint,
                                                             const trajectory::options& opt) {
    // Phase 1: boundary discontinuity search, bounded by the caller's search limit.
    const auto discontinuous_switching_point = find_discontinuous_velocity_switching_point(cursor, max_search_hint, opt);

    // Phase 2+3: continuous escape search, bounded by whichever is nearer: the discontinuous result or the caller's limit.
    const auto continuous_bound =
        discontinuous_switching_point.has_value() ? std::min(discontinuous_switching_point->point.s, max_search_hint) : max_search_hint;
    const auto continuous_switching_point = find_continuous_velocity_switching_point(cursor, continuous_bound, opt);

    // The continuous search was bounded by the discontinuous result, so it was only asked for an escape
    // that comes first. An escape at the same location is the same switching point seen without its
    // cause. The scan never steps over a boundary, but it does step onto one, and a cursor there reads
    // the far side. So where the curvature jumps, the bracket's end carries the far side's delta. That
    // sign change is the jump, not a root, and bisection converges onto the boundary from inside. The
    // boundary search evaluates both sides and classifies the jump, so we keep its switching point.
    //
    // We judge sameness at opt.epsilon because that is the bisection's own resolution. It stops once its
    // bracket is that narrow, so it can't place an escape more finely than that. Two points it can't
    // tell apart are one point.
    if (discontinuous_switching_point && continuous_switching_point &&
        opt.epsilon.wrap(continuous_switching_point->point.s) == opt.epsilon.wrap(discontinuous_switching_point->point.s)) {
        return discontinuous_switching_point;
    }

    return select_switching_point(discontinuous_switching_point, continuous_switching_point, opt.epsilon);
}

// Unified switching point search using a cache to avoid redundant work across iterations.
// Both acceleration and velocity switching points are searched, and the earlier one is returned.
// The cache retains the later result so it can be reused on the next call, and each cached
// entry bounds the search range of the opposite type.
//
// TODO(RSDK-12819): It is not entirely clear that separately
// searching for (filtered) acceleration switching points and then
// separately searching for (filtered) velocity switching points and
// taking the earlier one is entirely equivalent to searching once on
// the combined limit curve, since there could be curve crossings,
// which represent discontinuities on the limit curve. How should we
// handle those?
switching_point find_switching_point(switching_point_cache* cache, path::cursor cursor, const trajectory::options& opt) {
    const auto path_length = cursor.path().length();
    const auto cursor_position = cursor.position();

    const auto k_path_end_sentinel = switching_point::path_end(path_length);

    // Invalidate cache entries that have fallen behind the cursor.
    if (cache->next_accel && cache->next_accel->point.s <= cursor_position) {
        cache->next_accel = std::nullopt;
    }
    if (cache->next_vel && cache->next_vel->point.s <= cursor_position) {
        cache->next_vel = std::nullopt;
    }

    // Resolve accel first: it's a cheap segment walk and provides an upper bound for the
    // more expensive velocity search (which involves bisection).
    if (!cache->next_accel) {
        const auto bound = cache->next_vel ? cache->next_vel->point.s : path_length;
        cache->next_accel = find_acceleration_switching_point(cursor, bound, opt);
        if (cache->next_accel) {
            assert(!cache->next_accel->backward_accel ||
                   (cache->next_accel->kind == trajectory::switching_point_kind::k_nondifferentiable_extremum &&
                    cache->next_accel->backward_accel == arc_acceleration{0.0}));

            assert(!cache->next_accel->forward_accel ||
                   (cache->next_accel->kind == trajectory::switching_point_kind::k_discontinuous_curvature) ||
                   (cache->next_accel->kind == trajectory::switching_point_kind::k_nondifferentiable_extremum &&
                    cache->next_accel->forward_accel == arc_acceleration{0.0}));

        } else if (bound == path_length) {
            cache->next_accel = k_path_end_sentinel;
        }
    }

    // Resolve vel, bounded by the (now-current) accel entry.
    //
    // The found velocity switching point does not return a forwards acceleration value on
    // purpose. The reasoning is that integrating forwards from a velocity switching point
    // (should it come prior in the phase plane to the found acceleration switching point)
    // is that we will either be walking the limit curve or integrating forwards at max
    // acceleration and remaining below it. A continuous velocity switching point only
    // allows walking the limit curve. However a discontinuous switching point can result
    // in walking the limit curve and integrating at an acceleration in this range
    // [s_ddot_min, s_ddot_max] or remaining below the limit curve while integrating
    // forwards at s_ddot_max. So as to not duplicate work unnecessarily of choosing what
    // the forwards acceleration integration value should be in the case that a
    // discontinuous velocity switching point is found, it is a conscious design decision
    // to return std::nullopt for the forwards integration field of a found velocity
    // switching point.
    if (!cache->next_vel) {
        const auto bound = cache->next_accel ? cache->next_accel->point.s : path_length;
        cache->next_vel = find_velocity_switching_point(cursor, bound, opt);
        if (cache->next_vel) {
            assert(!cache->next_vel->backward_accel);
            assert(!cache->next_vel->forward_accel);
        } else if (bound == path_length) {
            cache->next_vel = k_path_end_sentinel;
        }
    }

    return select_switching_point(cache->next_accel, cache->next_vel, opt.epsilon).value_or(k_path_end_sentinel);
}

}  // namespace

trajectory::integration_observer::integration_observer() = default;
trajectory::integration_observer::~integration_observer() = default;

trajectory::integration_event_observer::integration_event_observer() = default;
trajectory::integration_event_observer::~integration_event_observer() = default;

void trajectory::integration_event_observer::on_started_forward_integration(const trajectory& traj, started_forward_event event) {
    on_event(traj, std::move(event));
}

void trajectory::integration_event_observer::on_hit_limit_curve(const trajectory& traj, limit_hit_event event) {
    on_event(traj, std::move(event));
}

void trajectory::integration_event_observer::on_started_backward_integration(const trajectory& traj, started_backward_event event) {
    on_event(traj, std::move(event));
}

void trajectory::integration_event_observer::on_trajectory_extended(const trajectory& traj, splice_event event) {
    on_event(traj, std::move(event));
}

// The chain knows nothing about paths. We hand it the path tangent and curvature where it expects a
// joint velocity and acceleration, which is a change of variables, and what comes back is the end
// point's motion per unit of arc length, dp/ds and d^2p/ds^2. The cap is on speed, so the evaluator
// reduces that motion to its magnitude ||dp/ds|| and the derivative of that magnitude,
// dp/ds . d^2p/ds^2 / ||dp/ds||.
trajectory::tcp_limits trajectory::tcp_limits::from(kinematics::chain chain, double max_linear_speed) {
    return tcp_limits{
        .max_linear_speed = max_linear_speed,
        // The evaluator runs once or twice per integration step, so it keeps one workspace rather
        // than allocating on each call. That makes one evaluator unsafe to call concurrently, but
        // every copy carries its own workspace, and trajectory::create takes its options by value,
        // so separate generations never share one.
        .evaluator = [chain = std::move(chain), storage = kinematics::chain::workspace{}](
                         const xvector<>& q,
                         const xvector<>& q_prime,
                         const xvector<>& q_double_prime) mutable -> std::optional<linear_speed_per_arc_velocity> {
            const auto fk = chain.forward_kinematics(chain.size() - 1, q, q_prime, q_double_prime, storage);
            const auto& v = fk.linear_velocity;
            const auto& a = fk.linear_acceleration;

            // Where the TCP does not move relative to the path the magnitude is zero, and its
            // derivative, 0 / 0, does not exist, so we say so by returning nothing. Anywhere else
            // the derivative is bounded by ||d^2p/ds^2||, so it is finite whenever the motion is.
            const double value = std::sqrt((v[0] * v[0]) + (v[1] * v[1]) + (v[2] * v[2]));
            if (value == 0.0) {
                return std::nullopt;
            }
            return linear_speed_per_arc_velocity{.value = value,
                                                 .arc_length_derivative = ((v[0] * a[0]) + (v[1] * a[1]) + (v[2] * a[2])) / value};
        },
    };
}

trajectory::trajectory(class path p, options opt, integration_points points)
    : path_{std::move(p)}, options_{std::move(opt)}, integration_points_{std::move(points)} {
    if (path_.empty() || path_.length() <= arc_length{0.0}) {
        throw std::invalid_argument{"Path must not be empty"};
    }

    // Must have at least 2 integration points (start and end)
    if (integration_points_.size() < 2) {
        throw std::invalid_argument{"Trajectory must have at least 2 integration points"};
    }

    // First point must be at t=0, s=0 (trajectory start)
    if (integration_points_.front().time != seconds{0.0}) {
        throw std::invalid_argument{"First integration point must have time == 0"};
    }

    if (integration_points_.front().s != arc_length{0.0}) {
        throw std::invalid_argument{"First integration point must have arc length == 0"};
    }

    // Last point must reach end of path
    if (integration_points_.back().s != path_.length()) {
        throw std::invalid_argument{"Last integration point must have arc length == path.length()"};
    }

    // Set duration from last integration point
    duration_ = integration_points_.back().time;
}

trajectory::trajectory(class path p, options opt) : path_{std::move(p)}, options_{std::move(opt)} {}

trajectory trajectory::create(class path p, options opt, integration_points points) {
    if (opt.max_velocity->shape(0) != p.dof()) {
        throw std::invalid_argument{"max_velocity DOF doesn't match path DOF"};
    }

    if (opt.max_acceleration->shape(0) != p.dof()) {
        throw std::invalid_argument{"max_acceleration DOF doesn't match path DOF"};
    }

    if (!xt::all(xt::isfinite(*opt.max_velocity) && *opt.max_velocity >= 0.0)) {
        throw std::invalid_argument{"max_velocity must be finite and non-negative"};
    }

    if (!xt::all(xt::isfinite(*opt.max_acceleration) && *opt.max_acceleration >= 0.0)) {
        throw std::invalid_argument{"max_acceleration must be finite and non-negative"};
    }

    if (!std::isfinite(opt.delta.count()) || opt.delta <= seconds{0.0}) {
        throw std::invalid_argument{"delta must be finite and positive"};
    }

    if (!std::isfinite(static_cast<double>(opt.epsilon)) || opt.epsilon <= 0.0) {
        throw std::invalid_argument{"epsilon must be finite and positive"};
    }

    if (opt.tcp.has_value()) {
        if (!(opt.tcp->max_linear_speed > 0.0) || !std::isfinite(opt.tcp->max_linear_speed)) {
            throw std::invalid_argument{"tcp.max_linear_speed must be a finite positive number"};
        }
        if (!opt.tcp->evaluator) {
            throw std::invalid_argument{"tcp.evaluator must be set"};
        }
    }

    if (points.empty()) {
        // Production path: run the TOTG algorithm to compute time-optimal parameterization.
        // Algorithm from Kunz & Stilman Section VI: phase plane (s, s_dot) integration.

        // Construct trajectory object early so we can pass it to observers during integration
        // Constructor initializes trajectory with initial point at rest (0, 0)
        trajectory traj{std::move(p), std::move(opt)};

        // The phase plane's northern wall: the supremum of the velocity MVC over any path. From
        // the unit-tangent constraint sum_i t_i^2 = 1, max_i |t_i| >= 1/sqrt(N) at every s, which
        // collapses |q_dot_i| <= v_max_i down to s_dot <= sqrt(N) * max v_max regardless of path
        // geometry. Used as a runaway detector for the backward solver's bracket expansion.
        const auto s_dot_upper_bound = std::sqrt(traj.path().dof()) * arc_velocity{xt::amax(*traj.options_.max_velocity)()};

        // TODO(RSDK-12769): Investigate how integration_cache fits into the future phase_plane and
        // phase_plane::cursor concepts. It isn't either of those things, but its path_cursor will
        // likely become a phase_plane::cursor.
        struct integration_cache {
            path::cursor::rich path_cursor;
            switching_point_cache switching_points;
        } cache{
            .path_cursor = traj.path_.create_cursor().enrich(),
            .switching_points = {},
        };

        const auto integrate_forward_from = [&traj, &cache](switching_point where) -> switching_point {
            // If we have no integration points yet, then this is the beginning of time. Otherwise, we are starting from
            // a switching point from which we started backwards integration. The backwards integration pass has put
            // that point into integration_points, but we want to overwrite it, or we will end up creating a duplicate
            // point. This is a little clunky, but we want backwards integration to put in the switching point so it can
            // "cap" the trajectory at the very end, without requiring another call into forward integration.
            auto current_time = [&]() {
                if (traj.integration_points_.empty()) {
                    return trajectory::seconds{0.0};
                }

                // Validate that backwards integration left the switching point as the end of the trajectory.
                assert(traj.integration_points_.back().s == where.point.s);
                assert(traj.integration_points_.back().s_dot == where.point.s_dot);
                assert(std::isnan(static_cast<double>(traj.integration_points_.back().s_ddot)) ||
                       (where.forward_accel && (*where.forward_accel == traj.integration_points_.back().s_ddot)));

                auto now = traj.integration_points_.back().time;
                traj.integration_points_.pop_back();
                traj.duration_ = traj.integration_points_.back().time;

                return now;
            }();
            auto current_point{std::move(where.point)};

            std::optional<switching_point_kind> current_kind{std::move(where.kind)};
            auto* first_forward_observer{traj.options_.observer};

            // The limit curves the probe computed at the end of the last step, and where. A step that
            // commits the probed point without moving it starts the next one exactly there, so these are
            // the curves the top of the loop would otherwise compute again.
            std::optional<std::pair<arc_length, limit_curves>> probed;

            while (true) {
                cache.path_cursor.seek(current_point.s);

                // Capture current segment before any seeking, so we can detect segment boundary crossings
                const auto current_segment = *cache.path_cursor;

                // The departure bounds of a free step at maximum acceleration, the only kind of step the
                // two-sided rule below adjusts.
                std::optional<trajectory::acceleration_bounds> free_departure;

                // Select acceleration for this integration step based on local situation.
                const auto [s_ddot_desired,
                            s_ddot_bounds] = [&]() -> std::tuple<arc_acceleration, std::optional<trajectory::acceleration_bounds>> {
                    if (std::exchange(current_kind, std::nullopt)) {
                        if (where.forward_accel) {
                            // A velocity switching point will never contain a forward acceleration value
                            // More information found in the find_switching_point function.
                            return {*where.forward_accel, std::nullopt};
                        }
                    }

                    const auto& q_prime = cache.path_cursor.tangent_ref();
                    const auto& q_double_prime = cache.path_cursor.curvature_ref();

                    // Check if we are currently at the velocity limit. If so, use tangent acceleration
                    // to follow the curve rather than max acceleration, which would immediately breach
                    // the limit and trigger bisection.
                    const auto vl = (probed && probed->first == current_point.s) ? probed->second
                                                                                 : compute_limit_curves(cache.path_cursor, traj.options_);
                    const auto s_dot_max_vel = vl.s_dot_max_vel;

                    // Find the upper limit for acceleration at this phase point.
                    const auto s_ddot_bounds = compute_acceleration_bounds(
                        q_prime, q_double_prime, current_point.s_dot, traj.options_.max_acceleration, traj.options_.epsilon);

                    // If we are at the velocity limit, evaluate acceleration bounds to see if we can follow it.
                    if (traj.options_.epsilon.wrap(current_point.s_dot) == traj.options_.epsilon.wrap(s_dot_max_vel)) {
                        const auto vel_curve_slope = compute_velocity_limit_slope(vl, traj.options_);

                        const auto s_ddot_tangent = vel_curve_slope * current_point.s_dot;

                        // We're trapped. This isn't following, so, don't mark it as following. We will intersect the
                        // limit curve and bisect, then try again.
                        if (s_ddot_tangent < s_ddot_bounds.s_ddot_min) {
                            return {s_ddot_bounds.s_ddot_min, std::nullopt};
                        }

                        // We can't escape either, so we should follow.
                        if (s_ddot_tangent < s_ddot_bounds.s_ddot_max) {
                            return {s_ddot_tangent, s_ddot_bounds};
                        }
                    }

                    // Either we aren't in a following case, or it looks like we can escape from here at max accel.
                    free_departure = s_ddot_bounds;
                    return {s_ddot_bounds.s_ddot_max, std::nullopt};
                }();

                // Compute candidate next point via Euler integration with desired acceleration
                auto next_point = euler_step(current_point, s_ddot_desired, traj.options_.delta, traj.options_.epsilon);

                // Forward integration should move forward in the phase plane
                if (next_point.s <= current_point.s) [[unlikely]] {
                    throw std::runtime_error{"TOTG algorithm error: forward integration must increase s"};
                }

                // Quantize to segment boundaries. If the step crossed or landed within epsilon of
                // the segment end, re-end the step there under the same acceleration. When the step
                // fell just short, this extends it slightly. This prevents leaving tiny slivers of
                // segments that cause geometry mismatches at the boundary. We use a doubled epsilon here
                // because we want a residual segment to have a length greater than epsilon.
                const auto double_epsilon = traj.options_.epsilon * 2.0;
                if (const auto segment = *cache.path_cursor; double_epsilon.wrap(next_point.s) >= double_epsilon.wrap(segment.end())) {
                    next_point = point_on_step(current_point, next_point, segment.end());
                }

                // Two-sided forward step. The step runs on current_segment, so the arrival bounds are that
                // segment's at the landing, even on its end. If the acceleration is outside them, retry once with
                // the arrival's upper bound, provided that is still within the departure bounds, and keep the retry
                // only if it is within the bounds where it lands. Otherwise keep the one-sided step. A landing above
                // the arrival side's curve has inverted bounds; that is a limit hit, which bisection handles.
                // XXEXPERIMENT begin: with TRAJEX_AFFINE, the interval at the locked landing replaces the retry.
                if (free_departure && xx_affine().affine_forward) {
                    auto& xa = xx_affine();
                    ++xa.forward;
                    const auto interval = compute_step_acceleration_interval(current_segment.tangent(current_point.s),
                                                                             current_segment.curvature(current_point.s),
                                                                             current_point.s_dot,
                                                                             current_segment.tangent(next_point.s),
                                                                             current_segment.curvature(next_point.s),
                                                                             next_point.s - current_point.s,
                                                                             traj.options_.max_acceleration,
                                                                             traj.options_.epsilon);
                    if (!interval) {
                        ++xa.forward_empty;
                    } else if (interval->s_ddot_max < s_ddot_desired) {
                        ++xa.forward_lowered;
                        next_point.s_dot = velocity_after_step(current_point.s_dot, interval->s_ddot_max, next_point.s - current_point.s);
                    }
                } else
                    // XXEXPERIMENT end
                    if (free_departure) {
                        const auto& eps = traj.options_.epsilon;
                        const auto arrival_bounds_at = [&](const phase_point& p) {
                            return compute_acceleration_bounds_unchecked(
                                current_segment.tangent(p.s), current_segment.curvature(p.s), p.s_dot, traj.options_.max_acceleration, eps);
                        };
                        const auto within = [&](arc_acceleration a, const trajectory::acceleration_bounds& b) {
                            return eps.wrap(b.s_ddot_min) <= eps.wrap(a) && eps.wrap(a) <= eps.wrap(b.s_ddot_max);
                        };
                        const auto upright = [](const trajectory::acceleration_bounds& b) { return b.s_ddot_min <= b.s_ddot_max; };

                        // A retry can only help when the arrival's upper bound is what excludes the chosen acceleration,
                        // and lowering the acceleration to it stays within the departure bounds.
                        const auto arrival = arrival_bounds_at(next_point);
                        if (upright(arrival) && !within(s_ddot_desired, arrival) && arrival.s_ddot_max >= free_departure->s_ddot_min &&
                            arrival.s_ddot_max <= s_ddot_desired) {
                            const auto corrected_accel = arrival.s_ddot_max;
                            auto corrected = euler_step(current_point, corrected_accel, traj.options_.delta, eps);
                            if (double_epsilon.wrap(corrected.s) >= double_epsilon.wrap(current_segment.end())) {
                                corrected = point_on_step(current_point, corrected, current_segment.end());
                            }
                            const auto corrected_arrival = arrival_bounds_at(corrected);
                            if (corrected.s > current_point.s && upright(corrected_arrival) && within(corrected_accel, corrected_arrival)) {
                                next_point = corrected;
                            }
                        }
                    }

                // Advance the path cursor to the arc length we just computed above. Note that this intentionally
                // moves us to the next segment if we are on a boundary. We want to evaluate limits against the constraints
                // as we will see them moving forward.
                cache.path_cursor.seek(next_point.s);
                const auto next_segment = *cache.path_cursor;

                // Compute the velocity limits at the probe point.
                const auto& next_curves = probed.emplace(next_point.s, compute_limit_curves(cache.path_cursor, traj.options_)).second;
                auto next_s_dot_max_acc = next_curves.s_dot_max_acc;
                auto next_s_dot_max_vel = next_curves.s_dot_max_vel;

                // If bounds were returned, we are following the limit curve. Try to get on the curve, if we can.
                if (s_ddot_bounds) {
                    if (traj.options_.epsilon.wrap(next_point.s_dot) == traj.options_.epsilon.wrap(next_s_dot_max_vel)) {
                        // Tangent following gave us a good estimate, clamp to the curve to avoid bisection in case of trivial overshoot.
                        next_point.s_dot = next_s_dot_max_vel;
                    } else {
                        // Tangent following didn't work well. The velocity limit curve is itself curvy here. See if this s value but
                        // clamped to the limit curve was reachable within the acceleration bounds.
                        const auto clamped = phase_point{next_point.s, next_s_dot_max_vel};
                        const auto slope = (clamped.s_dot - current_point.s_dot) / (clamped.s - current_point.s);
                        const auto s_ddot_to_clamped = slope * midpoint(current_point.s_dot, clamped.s_dot);

                        // If the point clamped to the velocity limit curve was reachable within the acceleration bounds, then
                        // take that as our next integration point. Otherwise, this is true overshoot or undershoot; just let
                        // either bisection or normal integration handle it.
                        if (s_ddot_to_clamped >= s_ddot_bounds->s_ddot_min && s_ddot_to_clamped <= s_ddot_bounds->s_ddot_max) {
                            next_point = clamped;
                        }
                    }
                }

                // If we hit the a limit curve, bisect until we have `next_point` in bounds,
                // `breach_point` out of bounds, and a separation less than our configured epsilon.
                const auto limit_hit_event = [&]() mutable -> std::optional<integration_observer::limit_hit_event> {
                    // `Divergent Behavior 4`: If we've crossed a segment boundary, check for a tangent
                    // discontinuity. An unblended junction (e.g. from Divergent Behavior 3) requires s_dot=0;
                    // the only safe thing to do is transition through zero velocity.
                    if (next_segment.start() != current_segment.start()) {
                        const auto current_end_tangent = current_segment.tangent(current_segment.end());
                        const auto next_start_tangent = next_segment.tangent(next_segment.start());
                        const auto dot = xt::sum(current_end_tangent * next_start_tangent);
                        if (traj.options_.epsilon.wrap(dot()) != traj.options_.epsilon.wrap(1.0)) {
                            return integration_observer::limit_hit_event{.breach = {.s = next_point.s, .s_dot = next_point.s_dot},
                                                                         .s_dot_max_acc = next_s_dot_max_acc,
                                                                         .s_dot_max_vel = arc_velocity(0.0)};
                        }
                    }

                    if (next_point.s_dot <= next_s_dot_max_acc && next_point.s_dot <= next_s_dot_max_vel) [[likely]] {
                        return std::nullopt;
                    }

                    auto breach_point = next_point;
                    auto breach_s_dot_max_acc = next_s_dot_max_acc;
                    auto breach_s_dot_max_vel = next_s_dot_max_vel;

                    // Reset next to the last known-feasible point (current_point) and recompute
                    // its path derivatives and velocity limits. next_s_dot_max_acc/vel were for
                    // the old next_point (now breach_point), not current_point.s.
                    //
                    // TODO(RSDK-12769): This is ugly and inefficient. Refactor to avoid all this manual tracking.
                    next_point = current_point;
                    cache.path_cursor.seek(next_point.s);

                    // Copied out rather than bound, because the bisection below seeks the
                    // cursor and both are read after it. Only a breach needs them, so they are
                    // made here rather than on every step.
                    xvector<> next_q_prime = cache.path_cursor.tangent_ref();
                    xvector<> next_q_double_prime = cache.path_cursor.curvature_ref();
                    const auto reset_curves = compute_limit_curves(cache.path_cursor, traj.options_);
                    next_s_dot_max_acc = reset_curves.s_dot_max_acc;
                    next_s_dot_max_vel = reset_curves.s_dot_max_vel;

                    while (traj.options_.epsilon.wrap(next_point.s) != traj.options_.epsilon.wrap(breach_point.s)) {
                        // Bisect along the step itself, which current_point and breach_point anchor, so
                        // that every point bisection accepts carries the step's acceleration.
                        const auto mid = point_on_step(current_point, breach_point, midpoint(next_point.s, breach_point.s));

                        cache.path_cursor.seek(mid.s);
                        const auto& mid_q_prime = cache.path_cursor.tangent_ref();
                        const auto& mid_q_double_prime = cache.path_cursor.curvature_ref();

                        // Compute the velocity limits at the midpoint.
                        const auto midpoint_curves = compute_limit_curves(cache.path_cursor, traj.options_);
                        const auto midpoint_s_dot_max_acc = midpoint_curves.s_dot_max_acc;
                        const auto midpoint_s_dot_max_vel = midpoint_curves.s_dot_max_vel;

                        // Use > here, because we really want the breach point to be on the violating side of the curve.
                        if (mid.s_dot > midpoint_s_dot_max_acc || mid.s_dot > midpoint_s_dot_max_vel) {
                            breach_point = mid;
                            breach_s_dot_max_acc = midpoint_s_dot_max_acc;
                            breach_s_dot_max_vel = midpoint_s_dot_max_vel;
                        } else {
                            next_point = mid;
                            xt::noalias(next_q_prime) = mid_q_prime;
                            xt::noalias(next_q_double_prime) = mid_q_double_prime;
                            next_s_dot_max_acc = midpoint_s_dot_max_acc;
                            next_s_dot_max_vel = midpoint_s_dot_max_vel;
                        }
                    }

                    cache.path_cursor.seek(breach_point.s);
                    const auto breach_segment = *cache.path_cursor;

                    // If we violated across a segment boundary, we need to do a switching point search.
                    // Check if current_point and breach_point are in different segments.
                    if (current_segment.start() != breach_segment.start()) {
                        return integration_observer::limit_hit_event{
                            .breach = breach_point, .s_dot_max_acc = breach_s_dot_max_acc, .s_dot_max_vel = breach_s_dot_max_vel};
                    }

                    // Determine which limit was violated and classify as source or sink. These curves
                    // can cross and we may violate both simultaneously. If the acceleration limit was
                    // violated it is classified first, and a sink there is a sink. If it is a source but
                    // the velocity limit was violated too, the velocity curve logic below decides.
                    //
                    // Either way, the violated curve is classified at next_point.s, and on the curve
                    // rather than at next_point.s_dot. Bisection leaves next_point in bounds and
                    // breach_point out of bounds, less than epsilon apart. A breach_point on the
                    // segment end resolves to the start of the next segment and returns above, so
                    // here both lie inside the current segment. The curve need not be differentiable
                    // between them even so: a Case 2 extremum, or a change in which joint (or pair of
                    // joints, for the acceleration curve) is binding, can fall in that interval, so
                    // only next_point reliably describes the curve we hit. Source and sink are
                    // properties of the curve itself: off the curve, the acceleration bounds differ
                    // from their values on it by an amount that scales with q''/q', which is
                    // unbounded on tight blends. The bounds are computed unchecked because on the
                    // curve they meet, and rounding may cross them.
                    //
                    // When the classification is numerical overshoot, we commit breach_point, clamped
                    // to the curve, as our next position. Committing next_point instead could leave
                    // delta_s at zero and spin the loop.

                    if (breach_point.s_dot >= breach_s_dot_max_acc) {
                        // Check whether trajectory naturally escapes or drives deeper into infeasible region.

                        // On the acceleration limit curve the feasible range of s_ddot collapses to a single
                        // value, which fixes the phase slope of any trajectory riding it.
                        const auto on_curve_bounds = compute_acceleration_bounds_unchecked(
                            next_q_prime, next_q_double_prime, next_s_dot_max_acc, traj.options_.max_acceleration, traj.options_.epsilon);
                        const auto next_phase_slope = on_curve_bounds.s_ddot_max / next_s_dot_max_acc;

                        // Compute acceleration curve slope by looking at next_point and a point before it.
                        const auto before_next = next_point.s - arc_length{traj.options_.epsilon};
                        if (next_point.s - before_next < traj.options_.epsilon * 0.5) {
                            // Couldn't get good separation, we need to search for a switching point.
                            return integration_observer::limit_hit_event{
                                .breach = breach_point, .s_dot_max_acc = breach_s_dot_max_acc, .s_dot_max_vel = breach_s_dot_max_vel};
                        }

                        cache.path_cursor.seek(before_next);
                        const auto& before_next_q_prime = cache.path_cursor.tangent_ref();
                        const auto& before_next_q_double_prime = cache.path_cursor.curvature_ref();

                        const auto before_next_s_dot_max_acc =
                            compute_acceleration_limit(before_next_q_prime, before_next_q_double_prime, traj.options_.max_acceleration);

                        const auto next_acc_curve_slope = (next_s_dot_max_acc - before_next_s_dot_max_acc) / (next_point.s - before_next);
                        if (next_phase_slope > next_acc_curve_slope) {
                            // The acceleration limit drops faster than we can follow. We need a switching
                            // point to start backward integration.
                            return integration_observer::limit_hit_event{
                                .breach = breach_point, .s_dot_max_acc = breach_s_dot_max_acc, .s_dot_max_vel = breach_s_dot_max_vel};
                        }

                        // The trajectory naturally escapes back to the feasible region. This was
                        // numerical overshoot from a source point. If the velocity limit was not also
                        // violated, commit the breach as our next position and clamp s_dot to the
                        // acceleration limit, mirroring the velocity-case escape patterns below. Without
                        // committing here the outer integrator's delta_s would be zero (since the
                        // bisection collapsed next_point onto current_point) and the loop would spin
                        // indefinitely. If the velocity limit was violated too, escaping here could commit
                        // a point above the velocity curve, so fall through and let it decide.
                        if (breach_point.s_dot <= breach_s_dot_max_vel) {
                            next_point = breach_point;
                            next_point.s_dot = breach_s_dot_max_acc;
                            return std::nullopt;
                        }
                    }

                    // We hit the velocity curve, possibly along with an acceleration curve judged a source
                    // above. Check if we are trapped, can escape, or can follow. Commits clamp to the lower
                    // of the two curves, which is the velocity curve unless both were violated.
                    const auto on_curve_bounds = compute_acceleration_bounds_unchecked(
                        next_q_prime, next_q_double_prime, next_s_dot_max_vel, traj.options_.max_acceleration, traj.options_.epsilon);
                    const auto min_phase_slope = on_curve_bounds.s_ddot_min / next_s_dot_max_vel;

                    // The bisection left the cursor elsewhere, and the curves are read from it.
                    cache.path_cursor.seek(next_point.s);
                    const auto vel_curve_slope =
                        compute_velocity_limit_slope(compute_limit_curves(cache.path_cursor, traj.options_), traj.options_);

                    if (min_phase_slope > vel_curve_slope) {
                        // The velocity curve drops faster than we can follow while respecting the
                        // acceleration bounds. We are trapped and need a switching point.
                        return integration_observer::limit_hit_event{
                            .breach = breach_point, .s_dot_max_acc = breach_s_dot_max_acc, .s_dot_max_vel = breach_s_dot_max_vel};
                    }

                    // Not trapped, so this was numerical overshoot, and we either escape or follow. If the
                    // velocity curve rises faster than we can accelerate, the trajectory falls away from it;
                    // otherwise its slope is within our acceleration authority and we can follow it. Either way,
                    // accept the breach point clamped to the lower of the two curves, which avoids starting in a
                    // forbidden region. If that is the velocity curve, the next iteration detects "at velocity
                    // limit" and chooses between tangent and maximum acceleration itself, avoiding repeated
                    // bisection.

                    next_point = breach_point;
                    next_point.s_dot = std::min(breach_s_dot_max_acc, breach_s_dot_max_vel);
                    return std::nullopt;
                }();

                const auto delta_s = next_point.s - current_point.s;
                const auto delta_s_dot = next_point.s_dot - current_point.s_dot;

                // No progress means either a limit too close for bisection to resolve, typically the curve
                // stepping down at a boundary just ahead, or a stall that would repeat forever.
                if (delta_s == arc_length{0.0}) {
                    if (!limit_hit_event) [[unlikely]] {
                        throw std::runtime_error{"TOTG algorithm error: forward integration made no progress without hitting a limit"};
                    }

                    traj.integration_points_.push_back({.time = current_time,
                                                        .s = current_point.s,
                                                        .s_dot = current_point.s_dot,
                                                        .s_ddot = arc_acceleration{std::numeric_limits<double>::quiet_NaN()}});

                    // On a first step, the observer is owed the forward start before the limit hit.
                    if (auto* const observer = std::exchange(first_forward_observer, nullptr)) {
                        observer->on_started_forward_integration(traj, {.start = {current_point.s, current_point.s_dot}});
                    }

                    if (traj.options_.observer) {
                        traj.options_.observer->on_hit_limit_curve(traj, *limit_hit_event);
                    }

                    cache.path_cursor.seek(current_point.s);
                    return find_switching_point(&cache.switching_points, cache.path_cursor.plain(), traj.options_);
                }

                const auto s_dot_average = midpoint(current_point.s_dot, next_point.s_dot);
                const auto dt = delta_s / s_dot_average;
                const auto s_ddot = delta_s_dot / dt;
                const auto next_time = current_time + dt;

                traj.integration_points_.push_back(
                    {.time = current_time, .s = current_point.s, .s_dot = current_point.s_dot, .s_ddot = s_ddot});

                if (auto* const observer = std::exchange(first_forward_observer, nullptr)) {
                    observer->on_started_forward_integration(traj, {.start = {current_point.s, current_point.s_dot}});
                }

                if (limit_hit_event) {
                    traj.integration_points_.push_back({.time = next_time,
                                                        .s = next_point.s,
                                                        .s_dot = next_point.s_dot,
                                                        .s_ddot = arc_acceleration{std::numeric_limits<double>::quiet_NaN()}});

                    if (traj.options_.observer) {
                        traj.options_.observer->on_hit_limit_curve(traj, *limit_hit_event);
                    }

                    // `Divergent Behavior 4`: We observed a tangent discontinuity; switch at the boundary with s_dot = 0.
                    if ((*limit_hit_event).s_dot_max_vel == arc_velocity{0.0}) {
                        return switching_point::tangent_discontinuity((*limit_hit_event).breach.s);
                    }

                    cache.path_cursor.seek(next_point.s);
                    return find_switching_point(&cache.switching_points, cache.path_cursor.plain(), traj.options_);
                }

                if (next_point.s == traj.path_.length()) {
                    traj.integration_points_.push_back({.time = next_time,
                                                        .s = next_point.s,
                                                        .s_dot = next_point.s_dot,
                                                        .s_ddot = arc_acceleration{std::numeric_limits<double>::quiet_NaN()}});

                    cache.path_cursor.seek(next_point.s);
                    return switching_point::path_end(next_point.s);
                }

                // Forward integration must increase s. The identical check earlier in this function
                // validates the raw step, but subsequent clamping and bisection can move next_point.
                // This guards against a bug in those operations producing backward or zero progress.
                if (next_point.s <= current_point.s) [[unlikely]] {
                    throw std::runtime_error{"TOTG algorithm error: forward integration must increase s"};
                }

                current_point = next_point;
                current_time = next_time;
            }
        };

        // We could, in theory, accumulate backwards points into the `integration_points_` array. This has the downside
        // that observers have access to those points. As currently designed, it would probably be unobservable since
        // there aren't events that fire between the event to indicate that backwards integration has started, and the event
        // that fires after a splice. But if such events were added later for some reason, the state of the integration points
        // array might be quite confusing. For now, use a separate buffer. Scope it to the mutable lambda because we want
        // to keep the allocation, at the logical cost of needing to clear it on entry to the function.

        // The `where` parameter is `const` because we intend to return it so that it will feed back
        // into `integrate_forward`. Intentional or accidental alteration would likely result in a bug.
        auto integrate_backwards_from = [&traj, &cache, &s_dot_upper_bound, backwards_points = trajectory::integration_points{}](
                                            const switching_point where) mutable {
            // Clear out any old state.
            backwards_points.clear();

            // Copy the cursor. We don't want to change cache.path_cursor, because that's where we will start forward integration from.
            //
            // TODO: This might be cleaner if the switching_point struct contained a path cursor.
            auto backwards_cursor = cache.path_cursor;

            if (traj.integration_points_.size() < 2) [[unlikely]] {
                throw std::runtime_error{"Backwards integration must have a forward trajectory to potentially intersect"};
            }

            if (where.point.s <= traj.integration_points_.front().s) [[unlikely]] {
                throw std::runtime_error{"Backwards integration cannot start at or before the beginning of the path"};
            }

            if (where.point.s < traj.integration_points_.back().s) {
                std::ostringstream oss;
                oss << "TOTG algorithm error: switching point is behind last forward integration point. "
                    << "Switching point: s=" << where.point.s << " s_dot=" << where.point.s_dot << ". "
                    << "Last forward point: s=" << traj.integration_points_.back().s << " s_dot=" << traj.integration_points_.back().s_dot;
                throw std::runtime_error{oss.str()};
            }

            if (traj.options_.observer) {
                traj.options_.observer->on_started_backward_integration(traj, {.start = where.point, .kind = where.kind});
            }

            // Sliding window for intersection detection. Both backward integration and the window
            // move monotonically left, so each forward segment is visited at most once.
            auto forward_window = std::prev(traj.integration_points_.end(), 2);

            // Record the switching point as our first backward point. If the switching point came with a forward accel,
            // record that. Otherwise, mark the point with an indeterminate forward acceleration. Forward integration
            // will figure out the proper acceleration.
            backwards_points.push_back(
                {.time = trajectory::seconds{0.0},
                 .s = where.point.s,
                 .s_dot = where.point.s_dot,
                 .s_ddot = where.forward_accel.value_or(arc_acceleration{std::numeric_limits<double>::quiet_NaN()})});

            // A backward step that lands above a limit curve is retried from the same point at half the step. A switching point's backward
            // trajectory should never meet the curve, so a hit is a step too coarse for the geometry, until the step stops moving.
            std::optional<trajectory::seconds> retry_dt;

            while (true) {
                const auto step_dt = retry_dt.value_or(traj.options_.delta);
                retry_dt.reset();
                const auto window_at_step_start = forward_window;

                const auto& current_point = backwards_points.back();
                backwards_cursor.seek(current_point.s);

                // The segment this step integrates into. Standing on the start of a segment (possibly because
                // backward integration got clamped to it), the cursor's natural resolution names the segment to
                // our right, which we are leaving; the step goes into the one on our left.
                auto into_segment_iter = backwards_cursor.base();
                if (current_point.s == (*into_segment_iter).start()) {
                    assert(into_segment_iter != traj.path().begin());
                    --into_segment_iter;
                }
                const auto into_segment = *into_segment_iter;

                // Compute the acceleration we should use at this phase point..
                const auto [s_ddot_desired, s_ddot_mandated] = [&] {
                    // If this is the first point in the backwards trajectory, then this is a switching point. If it has
                    // a backward acceleration set, we need to respect it.
                    if ((backwards_points.size() == 1) && where.backward_accel) {
                        return std::make_tuple(*where.backward_accel, true);
                    }

                    // Use the min acceleration in the segment we are integrating into.
                    const auto q_prime = into_segment.tangent(current_point.s);
                    const auto q_double_prime = into_segment.curvature(current_point.s);

                    const auto [s_ddot_min, _1] = compute_acceleration_bounds(
                        q_prime, q_double_prime, current_point.s_dot, traj.options_.max_acceleration, traj.options_.epsilon);

                    return std::make_tuple(s_ddot_min, false);
                }();

                // Compute candidate next point via Euler integration with negative dt and minimum acceleration.
                // Negative dt reverses time direction, reconstructing velocities that led to current point.
                // With s_ddot_min < 0 and dt < 0, s_dot increases (up) while s decreases (left).
                auto next_point = euler_step(current_point.s, current_point.s_dot, s_ddot_desired, -step_dt, traj.options_.epsilon);

                // Quantize to segment boundaries, just like we do for forward integration, against the start of
                // the segment we are integrating into. Snapping against the cursor's segment instead is a no-op
                // when we stand on its start, and a step longer than the segment to our left would then cross
                // that segment whole.
                const auto double_epsilon = traj.options_.epsilon * 2.0;
                if (double_epsilon.wrap(next_point.s) <= double_epsilon.wrap(into_segment.start())) {
                    next_point = point_on_step({current_point.s, current_point.s_dot}, next_point, into_segment.start());
                }

                // Backward integration must decrease s.
                if ((next_point.s >= current_point.s)) [[unlikely]] {
                    throw std::runtime_error{"TOTG algorithm error: backward integration must decrease s"};
                }

                // It should not be possible to integrate backwards to the beginning of time without
                // intersecting the forward trajectory along the way.
                if (next_point.s <= arc_length{0.0}) {
                    throw std::runtime_error{
                        "TOTG algorithm error: backward integration reached start without intersecting "
                        "forward trajectory - trajectory is infeasible (would require non-zero initial velocity)"};
                }

                // `Elaboration 1`: The naive Euler step uses s_ddot_min evaluated at current_point, but on curved
                // segments the acceleration field varies with position and velocity. Lock next_point.s from the naive
                // step and bisect on s_dot to find a velocity such that the acceleration connecting (next_point.s,
                // s_dot) to current_point equals s_ddot_min(next_point.s, s_dot). This makes each backward point
                // forward-reachable from its neighbor within acceleration bounds.
                if (!s_ddot_mandated) {
                    const auto delta_s = current_point.s - next_point.s;

                    // Compute geometry at next_point.s once. Since s is locked, q' and q'' are
                    // constant across all eval_residual calls. Use the cursor's natural segment
                    // resolution: at next_point.s the relevant geometry is the segment a forward-
                    // traversing particle is entering, which is the segment forward replay will
                    // depart from at this point. This is the same land-side semantics applied
                    // above when computing s_ddot_desired at current_point.
                    backwards_cursor.seek(next_point.s);
                    const auto& q_prime = backwards_cursor.tangent_ref();
                    const auto& q_double_prime = backwards_cursor.curvature_ref();

                    // Residual residual(s_dot) = required_s_ddot(s_dot) - s_ddot_min(next_point.s,
                    // s_dot). The root is the velocity where kinematic consistency and the
                    // acceleration field agree. required_s_ddot uses the same delta_s_dot / dt
                    // factoring as the forward and splice inter-point acceleration computations.
                    const auto required_s_ddot_at = [&](arc_velocity s_dot) {
                        const auto delta_s_dot = current_point.s_dot - s_dot;
                        const auto s_dot_average = midpoint(s_dot, current_point.s_dot);
                        const auto dt = delta_s / s_dot_average;
                        return delta_s_dot / dt;
                    };
                    const auto departure_bounds_at = [&](arc_velocity s_dot) {
                        return compute_acceleration_bounds_unchecked(
                            q_prime, q_double_prime, s_dot, traj.options_.max_acceleration, traj.options_.epsilon);
                    };

                    // The solve below can be run with an extra lower bound, the arrival end's, which in forward
                    // time is current_point. Without one it is the one-sided solve.
                    const auto naive_s_dot = next_point.s_dot;
                    const auto solve = [&](std::optional<arc_acceleration> arrival_floor) -> arc_velocity {
                        const auto eval_residual = [&](arc_velocity s_dot) {
                            auto lower = departure_bounds_at(s_dot).s_ddot_min;
                            if (arrival_floor) {
                                lower = std::max(lower, *arrival_floor);
                            }
                            return required_s_ddot_at(s_dot) - lower;
                        };
                        auto solved_s_dot = naive_s_dot;
                        const auto residual_naive = eval_residual(naive_s_dot);
                        if (traj.options_.epsilon.wrap(residual_naive) != traj.options_.epsilon.wrap(arc_acceleration{0.0})) {
                            // Slow path: solve required_s_ddot(s_dot) = s_ddot_min(next_point.s, s_dot) for
                            // s_dot. The residual is monotone in s_dot under the acceleration field, so a
                            // bracketed bisection finds the root.
                            constexpr auto straddles_zero = [k_zero_acceleration = arc_acceleration{0.0}](arc_acceleration a,
                                                                                                          arc_acceleration b) {
                                return (a <= k_zero_acceleration && b >= k_zero_acceleration) ||
                                       (a >= k_zero_acceleration && b <= k_zero_acceleration);
                            };

                            // Initial bracket: the realized s_dot delta around naive, padded by epsilon on each
                            // side. Wide enough to enclose the root in most cases; the expansion loop below
                            // handles the rest.
                            auto delta_s_dot = naive_s_dot - current_point.s_dot;
                            const auto other_bound = naive_s_dot - delta_s_dot;
                            auto s_dot_low =
                                std::max(arc_velocity{0.0}, std::min(naive_s_dot, other_bound) - arc_velocity{traj.options_.epsilon});
                            auto s_dot_high = std::max(naive_s_dot, other_bound) + arc_velocity{traj.options_.epsilon};
                            auto residual_low = eval_residual(s_dot_low);
                            auto residual_high = eval_residual(s_dot_high);
                            delta_s_dot = abs(delta_s_dot);

                            // Expansion: geometric doubling until the residuals straddle zero. The cap is twice
                            // the phase plane's northern wall -- one full doubling above the supremum of feasible
                            // s_dot -- and no kinematic root can live above it, so we throw rather than search further.
                            const auto s_dot_high_upper_bound = 2 * s_dot_upper_bound;
                            while (!straddles_zero(residual_low, residual_high)) {
                                delta_s_dot *= 2;
                                s_dot_low = std::max(arc_velocity{0.0}, s_dot_low - delta_s_dot);
                                s_dot_high += delta_s_dot;

                                if (s_dot_high > s_dot_high_upper_bound) [[unlikely]] {
                                    throw std::runtime_error{
                                        "Backward integration solver bracket expansion exceeded phase plane velocity ceiling"};
                                }

                                residual_low = eval_residual(s_dot_low);
                                residual_high = eval_residual(s_dot_high);
                            }

                            // Bisection: halve the bracket until the midpoint residual is within epsilon of
                            // zero (indistinguishable from the root at our resolution) or the bracket pinches
                            // sub-ULP (the FP-precision floor, ~53 halvings for double -- mechanically bounded,
                            // so no iteration counter). If the bracket ever loses its zero-straddle,
                            // monotonicity has broken down -- throw rather than silently wander.
                            while (true) {
                                if (!straddles_zero(residual_low, residual_high)) [[unlikely]] {
                                    throw std::runtime_error{"Backward integration solver bracket lost zero-straddle invariant"};
                                }
                                const auto s_dot_mid = midpoint(s_dot_low, s_dot_high);
                                if (s_dot_mid == s_dot_low || s_dot_mid == s_dot_high) [[unlikely]] {
                                    break;
                                }
                                const auto residual_mid = eval_residual(s_dot_mid);
                                if (traj.options_.epsilon.wrap(residual_mid) == traj.options_.epsilon.wrap(arc_acceleration{0.0})) {
                                    s_dot_low = s_dot_high = s_dot_mid;
                                    residual_low = residual_high = residual_mid;
                                    break;
                                }
                                if (straddles_zero(residual_low, residual_mid)) {
                                    s_dot_high = s_dot_mid;
                                    residual_high = residual_mid;
                                } else {
                                    s_dot_low = s_dot_mid;
                                    residual_low = residual_mid;
                                }
                            }

                            // Take whichever bracket endpoint has the smaller residual.
                            solved_s_dot = (abs(residual_low) <= abs(residual_high)) ? s_dot_low : s_dot_high;
                        }
                        return solved_s_dot;
                    };

                    // Two-sided backward step. Solve with the arrival end's lower bound, and keep the result only
                    // if its acceleration is also within both ends' upper bounds. An arrival end above its own
                    // curve has inverted bounds and contributes nothing. Otherwise, the one-sided solve.
                    std::optional<arc_velocity> two_sided_s_dot;
                    const auto arrival = compute_acceleration_bounds_unchecked(into_segment.tangent(current_point.s),
                                                                               into_segment.curvature(current_point.s),
                                                                               current_point.s_dot,
                                                                               traj.options_.max_acceleration,
                                                                               traj.options_.epsilon);
                    if (arrival.s_ddot_min <= arrival.s_ddot_max) {
                        const auto candidate = solve(arrival.s_ddot_min);
                        const auto a = required_s_ddot_at(candidate);
                        const auto& eps = traj.options_.epsilon;
                        if (eps.wrap(a) <= eps.wrap(departure_bounds_at(candidate).s_ddot_max) &&
                            eps.wrap(a) <= eps.wrap(arrival.s_ddot_max)) {
                            two_sided_s_dot = candidate;
                        }
                    }
                    // XXEXPERIMENT begin: the interval's answer for the same step, compared with the solve's.
                    {
                        auto& xa = xx_affine();
                        ++xa.backward;
                        const auto interval = compute_step_acceleration_interval(into_segment.tangent(current_point.s),
                                                                                 into_segment.curvature(current_point.s),
                                                                                 current_point.s_dot,
                                                                                 q_prime,
                                                                                 q_double_prime,
                                                                                 next_point.s - current_point.s,
                                                                                 traj.options_.max_acceleration,
                                                                                 traj.options_.epsilon);
                        std::optional<arc_velocity> interval_s_dot;
                        if (interval) {
                            interval_s_dot = velocity_after_step(current_point.s_dot, interval->s_ddot_min, next_point.s - current_point.s);
                        }
                        if (two_sided_s_dot && interval_s_dot) {
                            ++xa.both_feasible;
                            const double rel = std::abs(static_cast<double>(*two_sided_s_dot - *interval_s_dot)) /
                                               std::max(1e-12, static_cast<double>(*two_sided_s_dot));
                            xa.max_rel_diff = std::max(xa.max_rel_diff, rel);
                            if (rel <= 1e-9) {
                                ++xa.agree;
                            }
                        } else if (two_sided_s_dot) {
                            ++xa.only_solve;
                        } else if (interval_s_dot) {
                            ++xa.only_interval;
                        } else {
                            ++xa.neither;
                        }
                        if (xa.affine_backward) {
                            two_sided_s_dot = interval_s_dot;
                        }
                    }
                    // XXEXPERIMENT end
                    next_point.s_dot = two_sided_s_dot ? *two_sided_s_dot : solve(std::nullopt);
                }

                // Detect intersection between the backward step [next_point, current_point] and the
                // forward trajectory by sliding the forward window leftward.
                //
                // We interpolate both trajectories at the overlap endpoints and check whether backward
                // is above forward at either one. Two sub-cases:
                //
                //   Sign change (above at one, below at the other): the two piecewise-linear trajectories
                //   cross within the overlap. This is the precise case -- we know the crossing is within
                //   this forward segment.
                //
                //   Above at both endpoints: the crossing happened to the RIGHT of the overlap, in the
                //   gap between forward's last point and the limit curve. Forward bisection converges in
                //   s but not s_dot, so the last forward point can sit below the limit curve. Backward,
                //   starting from the limit curve, enters the overlap already above forward.
                //
                // Note that "backward above forward at both endpoints" can ONLY arise from the gap. For
                // backward to be falling (going down-left), s_ddot_min must be positive. That implies
                // s_ddot_max is also positive (since s_ddot_max >= s_ddot_min), so free forward
                // integration would be rising. And if forward were following a falling velocity curve,
                // its tangent acceleration would be negative -- but s_ddot_min > 0 means that tangent
                // acceleration is infeasible. So backward and forward can never both be falling, and the
                // above-at-both case is exclusively the gap scenario.
                //
                // NOTE: We do this check before checking to see if we have hit the velocity limit curve,
                // since we may be trying to intersect a forward trajectory that was following the curve.
                // If we check against the limit curve first, we might error out when we should have
                // intersected.
                auto intersection = traj.integration_points_.end();
                while (next_point.s < std::next(forward_window)->s) {
                    const auto& fwd_left = *forward_window;
                    const auto& fwd_right = *std::next(forward_window);

                    if (next_point.s >= fwd_left.s) {
                        // The backward step's left end is within this forward segment. Interpolate
                        // forward's s_dot at next_point.s and check if backward is above it. This
                        // catches both genuine crossings (backward rose above forward during this step)
                        // and the gap case (backward entered the overlap already above forward because
                        // it descended from the limit curve into the gap left by forward bisection).
                        const auto fwd_interp =
                            point_on_step({fwd_left.s, fwd_left.s_dot}, {fwd_right.s, fwd_right.s_dot}, next_point.s).s_dot;
                        if (next_point.s_dot > fwd_interp) {
                            intersection = forward_window;
                        }
                        // Hold position regardless: this is the rightmost segment that could overlap
                        // with the next backward step, so don't slide past it.
                        break;
                    }

                    // The backward step extends past this forward segment to the left. Check if
                    // backward is above forward at the segment's left boundary before sliding past.
                    if (current_point.s > fwd_left.s) {
                        const auto bwd_interp = point_on_step(next_point, {current_point.s, current_point.s_dot}, fwd_left.s).s_dot;
                        if (bwd_interp > fwd_left.s_dot) {
                            intersection = forward_window;
                            break;
                        }
                    }

                    if (forward_window == traj.integration_points_.begin()) {
                        break;
                    }
                    --forward_window;
                }

                if (intersection != traj.integration_points_.end()) {
                    // Splice the backward trajectory into forward trajectory at the intersection point.
                    // `intersection` pointed to the left endpoint of the intersecting segment; advance
                    // past it and truncate everything from there.
                    ++intersection;

                    // Only preserve pruned points if observer needs them for event reporting
                    if (traj.options_.observer) {
                        traj.frosts_.emplace_back(std::make_move_iterator(intersection),
                                                  std::make_move_iterator(end(traj.integration_points_)));
                    }
                    traj.integration_points_.erase(intersection, end(traj.integration_points_));

                    // Fix splice point kinematic consistency
                    //
                    // The last forward point has s_ddot computed for some point which we just removed. We need to
                    // recompute its s_ddot to connect to the first backward point, and compute the appropriate dt that
                    // makes this kinematically consistent.

                    auto& last_forward_point = traj.integration_points_.back();

                    // Access backwards points in reverse order (first backward point is closest to splice).
                    const auto backwards_points_reversed = std::ranges::reverse_view(std::as_const(backwards_points));
                    const auto& first_backward_point = backwards_points_reversed.front();

                    // Compute the position delta and the average velocity across the points.
                    const auto delta_s = first_backward_point.s - last_forward_point.s;
                    const auto mean_sdot = midpoint(last_forward_point.s_dot, first_backward_point.s_dot);

                    // Validate average velocity is non-zero to avoid division by zero.
                    if (traj.options_.epsilon.wrap(mean_sdot) == traj.options_.epsilon.wrap(arc_velocity{0.0})) {
                        throw std::runtime_error{"Splice point has near-zero average velocity - division by zero in dt computation"};
                    }

                    // Now we can compute the dt that moves us from the one point to the other.
                    const auto dt = delta_s / mean_sdot;
                    if (dt <= trajectory::seconds{0.0}) {
                        throw std::runtime_error{"Computed negative or zero dt at splice point - intersection detection error"};
                    }

                    // Compute the acceleration that connects last_forward_point to first_backward_point.
                    const auto computed_s_ddot = (first_backward_point.s_dot - last_forward_point.s_dot) / dt;

                    // TODO(RSDK-12981): Disabled because the acceleration required for the simple bridge from the
                    // penultimate forward to the penultimate backwards point is not guaranteed to fall within the
                    // feasible acceleration bounds at the penultimate forward point.

#ifdef TRAJEX_VALIDATE_ACCEL_BOUNDS_AT_SPLICE
                    // Query the path geometry at last_forward_point to validate that our computed acceleration is
                    // actually feasible.
                    backwards_cursor.seek(last_forward_point.s);
                    const auto& q_prime = backwards_cursor.tangent_ref();
                    const auto& q_double_prime = backwards_cursor.curvature_ref();

                    const auto [s_ddot_min, s_ddot_max] = compute_acceleration_bounds(
                        q_prime, q_double_prime, last_forward_point.s_dot, traj.options_.max_acceleration, traj.options_.epsilon);

                    if (traj.options_.epsilon.wrap(computed_s_ddot) < traj.options_.epsilon.wrap(s_ddot_min) ||
                        traj.options_.epsilon.wrap(computed_s_ddot) > traj.options_.epsilon.wrap(s_ddot_max)) {
                        std::ostringstream oss;
                        oss << "Splice point requires infeasible acceleration: " << "computed=" << static_cast<double>(computed_s_ddot)
                            << ", bounds=[" << static_cast<double>(s_ddot_min) << ", " << static_cast<double>(s_ddot_max) << "]";
                        throw std::runtime_error{oss.str()};
                    }
#endif

                    // Correct the acceleration value at the last forward point, and compute
                    // the total time we will use as a baseline for fixing up the timestamps of
                    // the backward points.
                    last_forward_point.s_ddot = computed_s_ddot;
                    auto total_time = last_forward_point.time + dt;

                    // Reserve space to avoid reallocations during bulk append. Note that this invalidates `last_forward_point`.
                    traj.integration_points_.reserve(traj.integration_points_.size() + backwards_points.size());

                    // Append backward trajectory with corrected timestamps.
                    const auto size = std::ranges::ssize(backwards_points_reversed);
                    for (std::remove_const_t<decltype(size)> i = 0; i != size; ++i) {
                        auto correcting = backwards_points_reversed[i];
                        correcting.time = total_time;
                        total_time += backwards_points_reversed[i].time;
                        traj.integration_points_.push_back(correcting);
                    }

                    // Update trajectory duration to reflect new endpoint before invoking callbacks.
                    // Observers receiving the trajectory by reference may query its duration.
                    traj.duration_ = traj.integration_points_.back().time;

                    // Notify observer that trajectory has been extended with finalized backward segment
                    if (traj.options_.observer) {
                        // Observer exists, so frosts_ must have been populated above
                        traj.options_.observer->on_trajectory_extended(traj, {.pruned = std::ranges::subrange(traj.frosts_.back())});
                    }

                    // Backwards integration has completed. Return the switching point so that forward
                    // integration can resume from there.
                    return where;
                }

                // Query geometry at candidate position to check if it would hit limit curves.
                // Backward integration hitting a limit curve indicates the trajectory is infeasible -
                // we cannot decelerate from the switching point without violating joint constraints.
                backwards_cursor.seek(next_point.s);
                const auto curves = compute_limit_curves(backwards_cursor, traj.options_);
                const auto s_dot_limit = std::min(curves.s_dot_max_acc, curves.s_dot_max_vel);

                if (s_dot_limit <= arc_velocity{0.0}) [[unlikely]] {
                    throw std::runtime_error{"TOTG algorithm error: velocity limit curve is non-positive during backward integration"};
                }

                // `Divergent Behavior 2`: Candidate exceeding limit curve is an algorithm error - trajectory is
                // infeasible. Being at the limit (within epsilon) is allowed - only exceeding it is rejected.
                if (traj.options_.epsilon.wrap(next_point.s_dot) > traj.options_.epsilon.wrap(s_dot_limit)) {
                    if ((current_point.s - next_point.s) >= arc_length{traj.options_.epsilon}) {
                        retry_dt = step_dt / 2.0;
                        forward_window = window_at_step_start;
                        continue;
                    }
                    throw std::runtime_error{"TOTG algorithm error: backward integration exceeded limit curve - trajectory is infeasible"};
                }

                // The point is feasible. Back-compute the acceleration that kinematically connects
                // this point to its predecessor, and derive dt from the average velocity over the step.
                // These are exact for the converged bisection velocity, and a reasonable approximation
                // when the bisection fell back to the naive velocity. Uses the same delta_v / dt
                // factoring as the forward inter-point and splice acceleration computations.
                const auto ds = current_point.s - next_point.s;
                const auto mean_v = midpoint(next_point.s_dot, current_point.s_dot);
                const auto dt = ds / mean_v;
                const auto delta_v = current_point.s_dot - next_point.s_dot;
                const auto back_computed_s_ddot = delta_v / dt;

                backwards_points.push_back({.time = dt, .s = next_point.s, .s_dot = next_point.s_dot, .s_ddot = back_computed_s_ddot});
            }
        };

        constexpr auto ensure_progress = [](const auto& integrate) {
            return [&integrate](const switching_point& from) {
                auto to = integrate(from);
                if (to.point.s <= from.point.s) [[unlikely]] {
                    std::ostringstream oss;
                    oss << "TOTG algorithm error: forward integration made no progress between switching points. "
                        << "From: s=" << from.point.s << " s_dot=" << from.point.s_dot << ". "
                        << "To: s=" << to.point.s << " s_dot=" << to.point.s_dot;
                    throw std::runtime_error{oss.str()};
                }
                return to;
            };
        };

        try {
            auto sp = switching_point::path_begin();
            while (sp.kind != switching_point_kind::k_path_end) {
                sp = integrate_backwards_from(ensure_progress(integrate_forward_from)(sp));
            }
        } catch (...) {
            // On any exception, notify any observer with the invalid trajectory before traj is destroyed.
            if (auto* const observer = traj.options_.observer) {
                auto current_exception = std::current_exception();
                std::shared_ptr<trajectory> invalid_trajectory;
                try {
                    invalid_trajectory = std::make_shared<trajectory>(std::move(traj));
                } catch (...) {  // NOLINT(bugprone-empty-catch)
                    // Presumably a `std::bad_alloc`, there isn't much more we can do. We will still call `on_failed` but
                    // no `trajectory` object will be provided. We will at least get the exception information collected.
                }
                observer->on_failed(std::move(current_exception), std::move(invalid_trajectory));
            }
            throw;
        }

        return traj;
    } else {
        // Test path: validate provided integration points
        // First point must be at t=0
        if (points.front().time != seconds{0.0}) {
            throw std::invalid_argument{"First integration point must have time == 0"};
        }

        // Pairwise validation using C++20 ranges
        auto pairs = std::views::iota(size_t{0}, points.size() - 1) |
                     std::views::transform([&](size_t i) { return std::pair{std::cref(points[i]), std::cref(points[i + 1])}; });

        for (const auto& [curr, next] : pairs) {
            // Times must be strictly increasing
            if (next.get().time <= curr.get().time) {
                throw std::invalid_argument{"Integration points must be sorted by strictly increasing time"};
            }

            // Arc lengths must be non-negative and within path bounds
            if (curr.get().s < arc_length{0.0} || curr.get().s > p.length()) {
                throw std::invalid_argument{"Integration point arc lengths must be in [0, path.length()]"};
            }

            // Arc lengths must be monotonically non-decreasing
            if (next.get().s < curr.get().s) {
                throw std::invalid_argument{"Integration point arc lengths must be monotonically non-decreasing"};
            }
        }

        if (points.back().s < arc_length{0.0} || points.back().s > p.length()) {
            throw std::invalid_argument{"Integration point arc lengths must be in [0, path.length()]"};
        }

        // Construct trajectory with integration points
        // Duration is set automatically in constructor from last integration point
        return trajectory{std::move(p), std::move(opt), std::move(points)};
    }
}

struct trajectory::sample trajectory::sample(trajectory::seconds t) const {
    if (t < trajectory::seconds{0.0} || t > duration_) {
        throw std::out_of_range{"Time out of trajectory bounds"};
    }

    return create_cursor().seek(t).sample();
}

trajectory::seconds trajectory::duration() const noexcept {
    return duration_;
}

const class path& trajectory::path() const noexcept {
    return path_;
}

size_t trajectory::dof() const noexcept {
    return path_.dof();
}

const trajectory::integration_points& trajectory::get_integration_points() const noexcept {
    return integration_points_;
}

const trajectory::options& trajectory::get_options() const noexcept {
    return options_;
}

trajectory::velocity_limits trajectory::get_velocity_limits(const path::cursor& cursor) const {
    return get_velocity_limits_detail(cursor).limits;
}

trajectory::velocity_limit_components trajectory::get_velocity_limit_components(const path::cursor& cursor) const {
    return get_velocity_limits_detail(cursor).components;
}

trajectory::velocity_limits_detail trajectory::get_velocity_limits_detail(const path::cursor& cursor) const {
    const auto curves = compute_limit_curves(cursor, options_);
    return {{curves.s_dot_max_acc, curves.s_dot_max_vel}, {curves.joint, curves.tcp}};
}

trajectory::acceleration_bounds trajectory::get_acceleration_bounds(const path::cursor& cursor, arc_velocity s_dot) const {
    const auto tangent = cursor.tangent();
    const auto curvature = cursor.curvature();
    return compute_acceleration_bounds(tangent, curvature, s_dot, options_.max_acceleration, options_.epsilon);
}

trajectory::velocity_limits trajectory::get_velocity_limits(const path::segment::view& segment, arc_length s) const {
    return get_velocity_limits_detail(segment, s).limits;
}

trajectory::velocity_limit_components trajectory::get_velocity_limit_components(const path::segment::view& segment, arc_length s) const {
    return get_velocity_limits_detail(segment, s).components;
}

trajectory::velocity_limits_detail trajectory::get_velocity_limits_detail(const path::segment::view& segment, arc_length s) const {
    // Only the TCP limit needs the configuration, so it is not computed without one.
    const auto tangent = segment.tangent(s);
    const auto curvature = segment.curvature(s);
    const auto curves = options_.tcp.has_value() ? compute_limit_curves(segment.configuration(s), tangent, curvature, options_)
                                                 : compute_joint_limit_curves(tangent, curvature, options_);
    return {{curves.s_dot_max_acc, curves.s_dot_max_vel}, {curves.joint, curves.tcp}};
}

trajectory::acceleration_bounds trajectory::get_acceleration_bounds(const path::segment::view& segment,
                                                                    arc_length s,
                                                                    arc_velocity s_dot) const {
    return compute_acceleration_bounds(segment.tangent(s), segment.curvature(s), s_dot, options_.max_acceleration, options_.epsilon);
}

trajectory::cursor trajectory::create_cursor() const {
    return cursor{this};
}

trajectory::cursor::cursor(const class trajectory* traj)
    : traj_{traj}, time_hint_{traj->integration_points_.begin()}, path_cursor_{traj->path_.create_cursor().enrich()} {
    // Constructor initializes cursor at trajectory start (t=0, s=0)
    // time_hint_ points to first integration point (if any)
    // path_cursor_ is at arc length 0 by default
}

const trajectory& trajectory::cursor::trajectory() const noexcept {
    return *traj_;
}

trajectory::seconds trajectory::cursor::time() const noexcept {
    return time_;
}

struct trajectory::sample trajectory::cursor::sample() const {
    struct sample out;
    sample(out);
    return out;
}

void trajectory::cursor::sample(struct trajectory::sample& into) const {
    if (*this == end()) [[unlikely]] {
        throw std::out_of_range{"Cannot sample cursor at sentinel position"};
    }

    assert(time_hint_ != traj_->get_integration_points().end());
    assert(time_hint_->time <= time_);

    // Use the time hint for O(1) lookup of the integration point at or before current time.
    // The hint is maintained by seek() to always point to the correct interval.
    const integration_point& p0 = *time_hint_;

    // Interpolate path space (s, s_dot, s_ddot) using piecewise constant acceleration between
    // integration points. This is the standard kinematic model: constant acceleration
    // produces linear velocity and quadratic position.
    const auto dt = time_ - p0.time;
    const auto s_dot = p0.s_dot + (p0.s_ddot * dt);
    const auto s_ddot = p0.s_ddot;

    // Query the path geometry at the current arc length position. The path_cursor_ has
    // already been positioned by update_path_cursor_position_ in seek().
    //
    // These bind to storage the cursor refills on its next move, so they are good only until
    // it seeks again. Nothing below seeks, and the expressions built from them are evaluated
    // into the sample before returning. A seek introduced between here and the return would
    // silently change what they refer to.
    const auto& q = path_cursor_.configuration_ref();
    const auto& q_prime = path_cursor_.tangent_ref();
    const auto& q_double_prime = path_cursor_.curvature_ref();

    // Convert from path space (s, s_dot, s_ddot) to joint space (q, q_dot, q_ddot) using the chain rule.
    //
    // This gives us the actual joint velocities and accelerations that result from
    // moving along the path at the computed path velocity and acceleration.

    // Kunz & Stilman equation 11
    const auto q_dot = q_prime * static_cast<double>(s_dot);

    // The second term captures the centripetal acceleration from
    // following a curved path. We cast s_dot to double here, loosing
    // dimensional safety, because we don't have a strong type for
    // v^2. That's OK, it is fairly clear what is going on.
    const auto s_dot_double = static_cast<double>(s_dot);

    // Kunz & Stilman equation 12
    const auto q_ddot = (q_prime * static_cast<double>(s_ddot)) + q_double_prime * (s_dot_double * s_dot_double);

    // Assign into the arrays `into` already holds rather than building new ones. Without the
    // noalias, xtensor may decide an expression could read the destination and evaluate into a
    // temporary first, allocating on every sample. These expressions read only the path
    // cursor's geometry, never `into`.
    into.time = time_;
    into.s = path_cursor_.position();
    xt::noalias(into.configuration) = q;
    xt::noalias(into.velocity) = q_dot;
    xt::noalias(into.acceleration) = q_ddot;
}

void trajectory::cursor::update_path_cursor_position_(seconds t) {
    // Postcondition: seek() must position time_hint_ correctly
    assert(time_hint_ != traj_->get_integration_points().end());
    assert(time_hint_->time <= t);

    // Interpolate arc length at time t using constant acceleration motion from time_hint_
    // s(t) = s0 + s_dot0 * dt + 0.5 * s_ddot0 * dt^2
    // This assumes piecewise constant acceleration between TOTG integration points

    const auto& p0 = *time_hint_;
    const auto dt = (t - p0.time);
    const auto s_interp = p0.s + (p0.s_dot * dt) + (0.5 * p0.s_ddot * dt * dt);

    // Clamp interpolated arc length to path bounds to handle floating point accumulation.
    // Even when t <= duration, s_interp can slightly exceed path.length() due to numerical
    // error in the kinematic integration, which would put the path cursor at sentinel.
    const auto s_clamped = std::min(s_interp, traj_->path_.length());

    // Position path cursor at clamped arc length
    path_cursor_.seek(s_clamped);
}

trajectory::cursor& trajectory::cursor::seek(seconds t) {
    // Use +/-infinity sentinels for out-of-bounds positions, matching the pattern used by
    // path::cursor. This allows algorithms to detect when they've stepped beyond trajectory
    // bounds without throwing exceptions on every overstep.
    if (t < seconds{0.0}) {
        time_ = seconds{-std::numeric_limits<double>::infinity()};
        return *this;
    }
    if (t > traj_->duration()) {
        time_ = seconds{std::numeric_limits<double>::infinity()};
        return *this;
    }

    time_ = t;

    assert(time_hint_ != traj_->get_integration_points().end());

    // Maintain a hint iterator pointing to the integration point at or before current time.
    // This provides O(1) amortized performance for sequential time queries (the common case
    // during sampling) by checking nearby integration points before falling back to binary
    // search for large time jumps.
    //
    // Strategy:
    // 1. Check if current hint is still valid (small forward step within same interval)
    // 2. Check adjacent intervals (common during uniform sampling)
    // 3. Binary search for large jumps (rare, but handles arbitrary seeks)
    //
    // TODO(RSDK-12770): Optimize hint update by detecting seek direction (forward vs backward from current
    // position). We can skip checks that won't work based on direction, simplifying logic and
    // potentially improving performance for directional sequential access patterns.

    const auto& points = traj_->get_integration_points();

    // Fast path: Check if current hint is still valid
    if (time_hint_ != points.end() && time_hint_->time <= t) {
        auto next_hint = time_hint_;
        ++next_hint;
        if (next_hint == points.end() || t < next_hint->time) {
            // Hint is still valid, O(1)
            update_path_cursor_position_(t);
            return *this;
        }
    }

    // Check forward by one (common in sequential forward sampling)
    if (time_hint_ != points.end()) {
        auto next_hint = time_hint_;
        ++next_hint;
        if (next_hint != points.end() && next_hint->time <= t) {
            auto next_next = next_hint;
            ++next_next;
            if (next_next == points.end() || t < next_next->time) {
                time_hint_ = next_hint;
                update_path_cursor_position_(t);
                return *this;
            }
        }
    }

    // Check backward by one (common in backward integration)
    if (time_hint_ != points.begin()) {
        auto prev_hint = time_hint_;
        --prev_hint;
        if (prev_hint->time <= t && t < time_hint_->time) {
            time_hint_ = prev_hint;
            update_path_cursor_position_(t);
            return *this;
        }
    }

    // Large jump - use binary search (O(log n))
    // Find first point with time > t (upper_bound)
    auto it =
        std::upper_bound(points.begin(), points.end(), t, [](seconds value, const integration_point& point) { return value < point.time; });

    // The point before upper_bound contains our time
    if (it == points.begin()) {
        // At or before first point
        time_hint_ = points.begin();
    } else {
        --it;
        time_hint_ = it;
    }

    update_path_cursor_position_(t);
    return *this;
}

trajectory::cursor& trajectory::cursor::seek_by(seconds dt) {
    return seek(time_ + dt);
}

// NOLINTNEXTLINE(readability-convert-member-functions-to-static): Must be non-static for consistent cursor API
std::default_sentinel_t trajectory::cursor::end() const noexcept {
    return std::default_sentinel;
}

bool operator==(const trajectory::cursor& c, std::default_sentinel_t) noexcept {
    return !std::isfinite(c.time_.count());
}

bool operator==(std::default_sentinel_t, const trajectory::cursor& c) noexcept {
    return !std::isfinite(c.time_.count());
}

}  // namespace viam::trajex::totg
