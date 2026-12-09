#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>

#include <viam/trajex/totg/time_scaled_cursor.hpp>
#include <viam/trajex/totg/trajectory.hpp>
#include <viam/trajex/totg/uniform_sampler.hpp>
#include <viam/trajex/types/hertz.hpp>

namespace viam::trajex::totg {

///
/// A cursor and a sampler that together sample a trajectory once per period of a fixed clock.
///
/// Built by `clocked_sampling_for`. Drive the cursor with the sampler directly, through
/// `advance` and the cursor's `sample`, or iterate `samples()`. Either way, every sample is
/// labelled on the clock, with velocity and acceleration describing the motion as executed.
///
struct clocked_sampling {
    ///
    /// Cursor traversing the trajectory at the rate that fits it to whole ticks.
    ///
    time_scaled_cursor<> cursor;

    ///
    /// Sampler placing one sample on every tick, the first and last on the trajectory's endpoints.
    ///
    uniform_sampler sampler;

    ///
    /// Creates a range over the samples.
    ///
    /// @return Range driving a copy of the cursor with a copy of the sampler
    ///
    trajectory::sampled<uniform_sampler, time_scaled_cursor<>> samples() const {
        return {cursor, sampler};
    }
};

///
/// Prepares to sample a trajectory on a fixed clock, traversing it in a chosen duration.
///
/// The duration is rounded up to a whole number of ticks, `n`, and the trajectory is traversed
/// uniformly at the rate that makes it last exactly `n` ticks. A duration within floating-point
/// rounding of a whole number of ticks counts as that number, so 1.1 seconds at 100 Hz is 110
/// ticks even though `1.1 * 100` evaluates a hair above 110. The `n + 1` samples are one period
/// apart, up to floating point. The first is at time zero on the trajectory's start, and the last
/// is at exactly `n / frequency` on its end.
///
/// The rate never exceeds `traj.duration() / duration`, so the traversal is never faster than
/// requested. A uniform slowdown preserves every limit the trajectory satisfies. Trajectories
/// prepared with the same duration and frequency get the same number of ticks, and finish on the
/// same time. With the default duration, this is the trajectory at full speed, stretched by less
/// than one tick to fit the clock.
///
/// @param traj Trajectory to sample
/// @param frequency Clock frequency
/// @param duration Duration to traverse the trajectory in. Defaults to the trajectory's duration.
///        A duration shorter than the trajectory's by no more than rounding is taken as the
///        trajectory's.
/// @return Cursor and sampler for the traversal
/// @throws std::invalid_argument if `frequency` is not positive and finite, if the trajectory's
///         duration is not positive, if `duration` is not finite or is shorter than the
///         trajectory's by more than rounding, or if the tick count is too large to represent
///
inline clocked_sampling clocked_sampling_for(const trajectory& traj,
                                             types::hertz frequency,
                                             std::optional<trajectory::seconds> duration = std::nullopt) {
    // A caller who writes a target and a frequency as literals hands us two values that are each
    // within one unit of roundoff of what they meant, and their product rounds once more. Three
    // units cover that, and we allow four. Anything further from a whole number of ticks, or from
    // the trajectory's duration, is what the caller asked for.
    constexpr double k_rounding_tolerance = 2.0 * std::numeric_limits<double>::epsilon();

    if (!std::isfinite(frequency.value) || frequency.value <= 0.0) {
        throw std::invalid_argument{"clocked_sampling_for: frequency must be positive and finite"};
    }
    const double optimal = traj.duration().count();
    if (!(optimal > 0.0)) {
        throw std::invalid_argument{"clocked_sampling_for: trajectory duration must be positive"};
    }
    double target = duration.value_or(traj.duration()).count();
    if (!std::isfinite(target) || target < optimal * (1.0 - k_rounding_tolerance)) {
        throw std::invalid_argument{"clocked_sampling_for: duration must be finite and no shorter than the trajectory's"};
    }
    target = std::max(target, optimal);

    const double product = target * frequency.value;
    const double nearest = std::round(product);
    const double ticks = (nearest > 0.0 && std::abs(product - nearest) <= product * k_rounding_tolerance) ? nearest : std::ceil(product);
    if (!(ticks < static_cast<double>(std::numeric_limits<std::size_t>::max()))) {
        throw std::invalid_argument{"clocked_sampling_for: duration and frequency produce too many ticks to count"};
    }

    // The cursor is given its duration as exactly `ticks / frequency`, the time of the last tick,
    // and derives its rate from that. The sampler is given its count directly rather than
    // recomputing one from that duration, because `ticks / frequency` times the frequency can land
    // a hair above `ticks` and round up to one tick too many.
    return {time_scaled_cursor<>{traj.create_cursor(), trajectory::seconds{ticks / frequency.value}},
            uniform_sampler{static_cast<std::size_t>(ticks) + 1}};
}

static_assert(trajectory_details::sized_sampler<uniform_sampler, time_scaled_cursor<>, struct trajectory::sample>);
static_assert(std::sized_sentinel_for<std::default_sentinel_t, trajectory::sampled<uniform_sampler, time_scaled_cursor<>>::iterator>);

}  // namespace viam::trajex::totg
