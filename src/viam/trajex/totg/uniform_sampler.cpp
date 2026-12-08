#include <viam/trajex/totg/uniform_sampler.hpp>

#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>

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
    return static_cast<std::size_t>(std::ceil(putative_samples) + 1);
}

double uniform_sampler::calculate_quantized_dt(double duration_sec, double frequency_hz) {
    const auto num_samples = calculate_quantized_samples(duration_sec, frequency_hz);

    // Recalculate dt to divide the duration evenly
    return duration_sec / static_cast<double>(num_samples - 1);
}

uniform_sampler uniform_sampler::quantized_for_duration(trajectory::seconds duration, types::hertz frequency) {
    return uniform_sampler{calculate_quantized_samples(duration.count(), frequency.value)};
}

uniform_sampler uniform_sampler::quantized_for_trajectory(const trajectory& traj,
                                                          types::hertz frequency,
                                                          trajectory::seconds start,
                                                          std::optional<double> speed) {
    const auto duration = traj.duration();
    if (start < trajectory::seconds{0.0}) {
        throw std::invalid_argument{"start must be non-negative"};
    }
    if (start >= duration) {
        throw std::invalid_argument{"start must be strictly less than the trajectory's duration"};
    }
    const auto span = duration - start;
    if (!speed) {
        return uniform_sampler{calculate_quantized_samples(span.count(), frequency.value), start};
    }

    if (std::isnan(*speed) || *speed <= 0.0 || *speed > 1.0) {
        throw std::invalid_argument{"speed must be in (0, 1]"};
    }

    // Unscaled sampling has a fixed span to cover, so it shrinks the sample spacing below the
    // period to land on the endpoint. A clocked consumer cannot tolerate that. Slowing down
    // frees us to choose the wall-clock span instead: round the requested one up to a whole
    // number of ticks, and take whatever speed that implies. Rounding up means the effective
    // speed never exceeds the requested one. The cursor positions are the same `linspace` over
    // the span as ever, so both endpoints are still sampled exactly.
    const auto num_samples = calculate_quantized_samples(span.count() / *speed, frequency.value);
    const double effective_speed = span.count() * frequency.value / static_cast<double>(num_samples - 1);

    uniform_sampler sampler{num_samples, start};
    sampler.scaling_ = time_scaling{.speed = effective_speed, .frequency = frequency.value, .start = start / effective_speed};
    return sampler;
}

bool uniform_sampler::advance(trajectory::cursor& cursor) {
    if (next_sample_ == num_samples_) {
        return false;
    }

    // Compute target time via `linspace` over [start_, duration] with a special case for
    // the exact endpoint.
    const auto when = (next_sample_ == num_samples_ - 1) ? 1.0 : static_cast<double>(next_sample_) / static_cast<double>(num_samples_ - 1);

    cursor.seek(trajectory::seconds{std::lerp(start_.count(), cursor.trajectory().duration().count(), when)});

    ++next_sample_;
    return true;
}

void uniform_sampler::sample(const trajectory::cursor& cursor, struct trajectory::sample& into) const {
    if (next_sample_ == 0) {
        throw std::logic_error{"uniform_sampler::sample called before advance"};
    }

    cursor.sample(into);
    if (!scaling_) {
        return;
    }

    // Compute the wall-clock time from the tick index rather than accumulating periods, so every
    // sample sits on its tick and the last lands exactly on the stretched span. Under the uniform
    // reparameterization `t = tau / speed`, the chain rule scales velocity by the speed and
    // acceleration by its square.
    const auto tick = static_cast<double>(next_sample_ - 1);
    into.time = scaling_->start + trajectory::seconds{tick / scaling_->frequency};
    into.velocity *= scaling_->speed;
    into.acceleration *= scaling_->speed * scaling_->speed;
}

std::optional<struct trajectory::sample> uniform_sampler::next(trajectory::cursor& cursor) {
    if (!advance(cursor)) {
        return std::nullopt;
    }

    std::optional<struct trajectory::sample> result{std::in_place};
    sample(cursor, *result);
    return result;
}

std::size_t uniform_sampler::remaining() const noexcept {
    return num_samples_ - next_sample_;
}

}  // namespace viam::trajex::totg
