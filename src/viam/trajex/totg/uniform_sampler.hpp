#pragma once

#include <cmath>
#include <cstddef>
#include <iterator>
#include <optional>
#include <utility>

#include <viam/trajex/totg/export.hpp>
#include <viam/trajex/totg/trajectory.hpp>
#include <viam/trajex/types/hertz.hpp>

namespace viam::trajex::totg {

///
/// Uniform time-step sampler.
///
/// Samples a trajectory at regular time intervals over the closed range `[start, duration]`,
/// where `start` defaults to zero and `duration` is the duration of the cursor it drives. Non-zero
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
    /// @param traj Trajectory to sample
    /// @param frequency Target sample rate, subject to per-trajectory quantization
    /// @param start Time at which the first sample lands. Defaults to zero.
    /// @return uniform_sampler covering [start, traj.duration()]
    /// @throws std::invalid_argument if `start` is negative or is not strictly less than the trajectory's duration
    ///
    static uniform_sampler quantized_for_trajectory(const trajectory& traj,
                                                    types::hertz frequency,
                                                    trajectory::seconds start = trajectory::seconds{0.0});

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
    /// to build one and where to put it.
    ///
    /// The samples are spread over `[start, cursor.duration()]` on the cursor's own clock, so
    /// the same sampler works over a trajectory's cursor or over a cursor layered on one.
    ///
    /// @param cursor Cursor to advance
    /// @return True if the cursor was advanced, false if the trajectory is exhausted
    ///
    template <trajectory_details::sampling_cursor<struct trajectory::sample> C>
    bool advance(C& cursor);

    ///
    /// Gets the next sample, advancing the cursor to it.
    ///
    /// Equivalent to `advance()` followed by `cursor.sample()`. Allocates a sample per call;
    /// callers sampling in a loop should prefer `advance()` with the cursor's filling
    /// `sample()` overload and reuse one destination.
    ///
    /// @param cursor Cursor to sample and advance
    /// @return Sample at current cursor time, or nullopt if past trajectory end
    ///
    template <trajectory_details::sampling_cursor<struct trajectory::sample> C>
    std::optional<struct trajectory::sample> next(C& cursor);

    ///
    /// Gets the number of samples the sampler has yet to produce.
    ///
    /// @return Samples left before the sampler is exhausted
    ///
    std::size_t remaining() const noexcept;

   private:
    std::size_t num_samples_;
    std::size_t next_sample_ = 0;
    trajectory::seconds start_;
};

template <trajectory_details::sampling_cursor<struct trajectory::sample> C>
bool uniform_sampler::advance(C& cursor) {
    if (next_sample_ == num_samples_) {
        return false;
    }

    // Compute target time via `linspace` over [start_, duration] with a special case for
    // the exact endpoint.
    const auto when = (next_sample_ == num_samples_ - 1) ? 1.0 : static_cast<double>(next_sample_) / static_cast<double>(num_samples_ - 1);

    cursor.seek(trajectory::seconds{std::lerp(start_.count(), cursor.duration().count(), when)});

    ++next_sample_;
    return true;
}

template <trajectory_details::sampling_cursor<struct trajectory::sample> C>
std::optional<struct trajectory::sample> uniform_sampler::next(C& cursor) {
    if (!advance(cursor)) {
        return std::nullopt;
    }

    std::optional<struct trajectory::sample> result{std::in_place};
    cursor.sample(*result);
    return result;
}

// Verify that uniform_sampler satisfies the sampler concepts. It knows its sample count from
// construction, so it is sized, and a range over it can report how many samples remain.
static_assert(trajectory_details::sampler<uniform_sampler, trajectory::cursor, struct trajectory::sample>);
static_assert(trajectory_details::sized_sampler<uniform_sampler, trajectory::cursor, struct trajectory::sample>);
static_assert(std::sized_sentinel_for<std::default_sentinel_t, trajectory::sampled<uniform_sampler>::iterator>);

}  // namespace viam::trajex::totg
