#include <viam/trajex/totg/uniform_sampler.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

#include <viam/trajex/totg/trajectory.hpp>

namespace viam::trajex::totg {

uniform_sampler::uniform_sampler(std::size_t num_samples, trajectory::seconds start) : num_samples_{num_samples}, start_{start} {}

std::size_t uniform_sampler::calculate_quantized_samples(double duration_sec, double frequency_hz) {
    if (duration_sec <= 0.0 || frequency_hz <= 0.0) {
        throw std::invalid_argument{"duration and frequency must both be positive"};
    }

    const double putative_samples = duration_sec * frequency_hz;

    if (!std::isfinite(putative_samples)) {
        throw std::invalid_argument{"duration and frequency produce non-finite sample count"};
    }

    // Round up to ensure we slightly oversample, then add 1 to get at
    // least 2 samples (start and end).
    const double samples = std::ceil(putative_samples) + 1;
    if (!(samples < static_cast<double>(std::numeric_limits<std::size_t>::max()))) {
        throw std::invalid_argument{"duration and frequency produce too many samples to count"};
    }
    return static_cast<std::size_t>(samples);
}

double uniform_sampler::calculate_quantized_dt(double duration_sec, double frequency_hz) {
    const auto num_samples = calculate_quantized_samples(duration_sec, frequency_hz);

    // Recalculate dt to divide the duration evenly
    return duration_sec / static_cast<double>(num_samples - 1);
}

uniform_sampler uniform_sampler::quantized_for_duration(trajectory::seconds duration, types::hertz frequency) {
    return uniform_sampler{calculate_quantized_samples(duration.count(), frequency.value)};
}

uniform_sampler uniform_sampler::quantized_for_trajectory(const trajectory& traj, types::hertz frequency, trajectory::seconds start) {
    const auto duration = traj.duration();
    if (start < trajectory::seconds{0.0}) {
        throw std::invalid_argument{"start must be non-negative"};
    }
    if (start >= duration) {
        throw std::invalid_argument{"start must be strictly less than the trajectory's duration"};
    }
    const auto span = duration - start;
    return uniform_sampler{calculate_quantized_samples(span.count(), frequency.value), start};
}

std::size_t uniform_sampler::remaining() const noexcept {
    return num_samples_ - next_sample_;
}

}  // namespace viam::trajex::totg
