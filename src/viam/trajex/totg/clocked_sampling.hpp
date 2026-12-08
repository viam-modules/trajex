#pragma once

#include <cmath>
#include <cstddef>
#include <iterator>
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
/// The span is rounded up to a whole number of ticks, `n = ceil(duration * frequency)`, and the
/// trajectory is traversed uniformly at the rate that makes it last exactly `n` ticks. The `n + 1`
/// samples are then one period apart, up to floating point, with the first at time zero on the
/// trajectory's start and the last at `n / frequency` on its end. The rate never exceeds
/// `traj.duration() / duration`, so the traversal is never faster than requested, and a uniform
/// slowdown preserves every limit the trajectory satisfies.
///
/// Trajectories prepared with the same duration and frequency get the same number of ticks, so
/// they finish on the same tick. With the default duration, this is the trajectory at full speed,
/// stretched by less than one tick to fit the clock.
///
/// @param traj Trajectory to sample
/// @param frequency Clock frequency
/// @param duration Duration to traverse the trajectory in. Defaults to the trajectory's duration.
/// @return Cursor and sampler for the traversal
/// @throws std::invalid_argument if `frequency` is not positive and finite, if the trajectory's
///         duration is not positive, or if `duration` is not finite or is shorter than the
///         trajectory's duration
///
inline clocked_sampling clocked_sampling_for(const trajectory& traj,
                                             types::hertz frequency,
                                             std::optional<trajectory::seconds> duration = std::nullopt) {
    if (!std::isfinite(frequency.value) || frequency.value <= 0.0) {
        throw std::invalid_argument{"clocked_sampling_for: frequency must be positive and finite"};
    }
    const double optimal = traj.duration().count();
    if (!(optimal > 0.0)) {
        throw std::invalid_argument{"clocked_sampling_for: trajectory duration must be positive"};
    }
    const double target = duration.value_or(traj.duration()).count();
    if (!std::isfinite(target) || target < optimal) {
        throw std::invalid_argument{"clocked_sampling_for: duration must be finite and no shorter than the trajectory's"};
    }
    const double ticks = std::ceil(target * frequency.value);
    if (!std::isfinite(ticks)) {
        throw std::invalid_argument{"clocked_sampling_for: duration and frequency produce a non-finite tick count"};
    }

    // Rounding the tick count up is what keeps the rate at or below one: `ticks` is at least
    // `target * frequency`, which is at least `optimal * frequency`, and a correctly rounded
    // quotient of a number by one no smaller than it cannot exceed one. The sample count is handed
    // to the sampler rather than recomputed from the scaled duration, because `ticks / frequency`
    // multiplied back by the frequency can land a hair above `ticks` and round up to one more.
    const double rate = (optimal * frequency.value) / ticks;
    return {time_scaled_cursor<>{traj.create_cursor(), rate}, uniform_sampler{static_cast<std::size_t>(ticks) + 1}};
}

static_assert(trajectory_details::sized_sampler<uniform_sampler, time_scaled_cursor<>, struct trajectory::sample>);
static_assert(std::sized_sentinel_for<std::default_sentinel_t, trajectory::sampled<uniform_sampler, time_scaled_cursor<>>::iterator>);

}  // namespace viam::trajex::totg
