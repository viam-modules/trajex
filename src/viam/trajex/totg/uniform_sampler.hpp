#pragma once

#include <cstddef>
#include <iterator>
#include <optional>

#include <viam/trajex/totg/export.hpp>
#include <viam/trajex/totg/trajectory.hpp>
#include <viam/trajex/types/hertz.hpp>

namespace viam::trajex::totg {

///
/// Uniform time-step sampler.
///
/// Samples a trajectory at regular time intervals over the closed range `[start, duration]`,
/// where `start` defaults to zero and `duration` is the trajectory's duration. Non-zero
/// `start` values support chaining samplers across trajectory boundaries without
/// duplicating the seam sample.
///
class VIAM_TRAJEX_TOTG_API uniform_sampler {
   public:
    ///
    /// Constructs uniform sampler with sample count and a starting time.
    ///
    /// @param num_samples Total number of samples to generate
    /// @param start Time at which the first sample lands. Defaults to zero.
    ///
    explicit uniform_sampler(std::size_t num_samples, trajectory::seconds start = trajectory::seconds{0.0});

    ///
    /// Creates uniform sampler with adjusted timestep to hit duration endpoint exactly.
    ///
    /// Calculates number of samples needed for the given frequency, rounds up to ensure
    /// endpoint coverage, then adjusts dt to land exactly on duration.
    /// Slightly oversamples to guarantee endpoint hit.
    ///
    /// @param duration Duration to quantize over
    /// @param frequency Desired sampling frequency
    /// @return uniform_sampler with dt adjusted to align with duration
    ///
    static uniform_sampler quantized_for_duration(trajectory::seconds duration, types::hertz frequency);

    ///
    /// Creates uniform sampler whose first sample lands at `start` and whose last sample
    /// lands exactly at the trajectory's duration.
    ///
    /// Quantization adjusts the internal sample spacing so an integer number of samples
    /// covers `[start, traj.duration()]` with both endpoints hit. The effective dt is
    /// approximately `1 / frequency` but is adjusted per-call to fit the requested span.
    ///
    /// With the default `start = 0`, this is the standard "sample the whole trajectory"
    /// behavior. Non-zero `start` lets a caller chain samplers across trajectory
    /// transitions by skipping past the seam (which the previous sampler already emitted
    /// as its terminal sample).
    ///
    /// When `speed` is given, the trajectory is traversed uniformly slower than time-optimal,
    /// on a wall clock that ticks at exactly `1 / frequency`. Rather than adjusting the
    /// sample spacing to fit the span, the span is stretched to a whole number of ticks, so the
    /// effective speed is at most `speed` and both endpoints are still sampled exactly. Samples
    /// then report wall-clock time, and velocity and acceleration scaled by the effective speed
    /// and its square. A uniform slowdown preserves every joint velocity, joint acceleration,
    /// and TCP speed limit the trajectory satisfied. Passing `speed = 1` yields tick-exact
    /// sampling at full speed, stretched by at most one tick.
    ///
    /// @param traj Trajectory to sample
    /// @param frequency Target sample rate, subject to per-trajectory quantization, or the exact
    ///        wall-clock rate when `speed` is given
    /// @param start Time at which the first sample lands. Defaults to zero.
    /// @param speed Fraction of time-optimal speed, in (0, 1]. Defaults to unscaled sampling.
    /// @return uniform_sampler covering [start, traj.duration()]
    /// @throws std::invalid_argument if `start` is negative or is not strictly less than the trajectory's duration,
    ///         or if `speed` is not in (0, 1]
    ///
    static uniform_sampler quantized_for_trajectory(const trajectory& traj,
                                                    types::hertz frequency,
                                                    trajectory::seconds start = trajectory::seconds{0.0},
                                                    std::optional<double> speed = std::nullopt);

    ///
    /// Calculates adjusted timestep for quantized sampling.
    ///
    /// Exposes the core quantization calculation for testing and custom use.
    ///
    /// @param duration_sec Duration in seconds
    /// @param frequency_hz Frequency in Hz
    /// @return Adjusted timestep in seconds
    /// @throws std::invalid_argument if values are non-positive or exceed limits
    ///
    static double calculate_quantized_dt(double duration_sec, double frequency_hz);

    ///
    /// Calculates number of samples for quantized sampling.
    ///
    /// Exposes the sample count calculation for testing and custom use.
    ///
    /// @param duration_sec Duration in seconds
    /// @param frequency_hz Frequency in Hz
    /// @return Number of samples that will be generated
    /// @throws std::invalid_argument if values are non-positive or exceed limits
    ///
    static std::size_t calculate_quantized_samples(double duration_sec, double frequency_hz);

    ///
    /// Advances the cursor to the next sample time.
    ///
    /// Positions the cursor without producing a sample, leaving the caller to decide whether
    /// to build one and where to put it. Build it with this sampler's `sample()`, not the
    /// cursor's: only the former applies a time scaling.
    ///
    /// @param cursor Cursor to advance
    /// @return True if the cursor was advanced, false if the trajectory is exhausted
    ///
    bool advance(trajectory::cursor& cursor);

    ///
    /// Samples the trajectory at the position of the most recent `advance()`.
    ///
    /// Without a time scaling this is exactly the cursor's filling `sample()`. With one, the
    /// time is replaced by the wall-clock time of the tick and the velocity and acceleration
    /// are scaled to match.
    ///
    /// @param cursor Cursor most recently positioned by `advance()`
    /// @param into Destination sample, overwritten entirely
    /// @throws std::logic_error if `advance()` has not been called
    ///
    void sample(const trajectory::cursor& cursor, struct trajectory::sample& into) const;

    ///
    /// Gets next sample, advancing cursor by dt.
    ///
    /// Equivalent to `advance()` followed by `sample()`. Allocates a sample per call;
    /// callers sampling in a loop should prefer `advance()` with the filling `sample()` and
    /// reuse one destination.
    ///
    /// @param cursor Cursor to sample and advance
    /// @return Sample at current cursor time, or nullopt if past trajectory end
    ///
    std::optional<struct trajectory::sample> next(trajectory::cursor& cursor);

    ///
    /// Gets the number of samples the sampler has yet to produce.
    ///
    /// @return Samples left before the sampler is exhausted
    ///
    std::size_t remaining() const noexcept;

   private:
    // A uniform slowdown applied on a wall clock ticking at `frequency`. The speed is the
    // effective one after stretching the span to whole ticks, and `start` is the wall-clock
    // time of the first sample.
    struct time_scaling {
        double speed;
        double frequency;
        trajectory::seconds start;
    };

    std::size_t num_samples_;
    std::size_t next_sample_ = 0;
    trajectory::seconds start_;
    std::optional<time_scaling> scaling_;
};

// Verify that uniform_sampler satisfies the sampler concepts. It knows its sample count from
// construction, so it is sized, and a range over it can report how many samples remain.
static_assert(trajectory_details::sampler<uniform_sampler, trajectory::cursor, struct trajectory::sample>);
static_assert(trajectory_details::sized_sampler<uniform_sampler, trajectory::cursor, struct trajectory::sample>);
static_assert(std::sized_sentinel_for<std::default_sentinel_t, trajectory::sampled<uniform_sampler>::iterator>);

}  // namespace viam::trajex::totg
