#pragma once

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <utility>

#include <viam/trajex/totg/trajectory.hpp>

namespace viam::trajex::totg {

///
/// Cursor that traverses another cursor uniformly slower.
///
/// Wraps a cursor on some clock `tau` and presents it on a clock `t`, with `tau = rate * t` for a
/// constant rate in (0, 1]. Seeking to `t` seeks the inner cursor to `rate * t`. A sample reports
/// the time `t`, the inner cursor's configuration unchanged, its velocity scaled by `rate`, and its
/// acceleration scaled by `rate` squared, which is the chain rule applied to the reparameterization.
/// The duration is the inner cursor's duration divided by the rate.
///
/// A uniform slowdown preserves every joint velocity, joint acceleration, and TCP speed limit the
/// inner trajectory satisfies, and its path and endpoints exactly.
///
/// @tparam Inner Cursor being traversed
///
template <trajectory_details::sampling_cursor<struct trajectory::sample> Inner = trajectory::cursor>
class time_scaled_cursor {
   public:
    ///
    /// Constructs a cursor traversing `inner` at `rate` times its own speed.
    ///
    /// The new cursor starts at time zero, with `inner` sought to its own start.
    ///
    /// @param inner Cursor to traverse
    /// @param rate Speed relative to `inner`, in (0, 1]
    /// @throws std::invalid_argument if `rate` is not in (0, 1]
    ///
    time_scaled_cursor(Inner inner, double rate);

    ///
    /// Gets the current time on this cursor's clock.
    ///
    /// @return Current time
    ///
    trajectory::seconds time() const noexcept;

    ///
    /// Gets the duration on this cursor's clock.
    ///
    /// @return Inner cursor's duration divided by the rate
    ///
    trajectory::seconds duration() const noexcept;

    ///
    /// Gets the rate at which this cursor traverses the inner one.
    ///
    /// @return Rate in (0, 1]
    ///
    double rate() const noexcept;

    ///
    /// Gets the inner cursor, positioned at the time corresponding to this cursor's.
    ///
    /// @return Inner cursor
    ///
    const Inner& inner() const noexcept;

    ///
    /// Seeks to a time on this cursor's clock.
    ///
    /// Seeking to exactly `duration()` positions the inner cursor exactly at its own end. Seeking
    /// past `duration()` leaves this cursor equal to `std::default_sentinel`.
    ///
    /// @param t Time to seek to
    /// @return Reference to this cursor
    ///
    time_scaled_cursor& seek(trajectory::seconds t);

    ///
    /// Samples at the current position.
    ///
    /// @return Sample on this cursor's clock
    /// @throws Whatever the inner cursor's `sample` throws, such as at the sentinel position
    ///
    struct trajectory::sample sample() const;

    ///
    /// Samples at the current position into caller-provided storage.
    ///
    /// @param into Destination sample, overwritten entirely
    /// @throws Whatever the inner cursor's `sample` throws, such as at the sentinel position
    ///
    void sample(struct trajectory::sample& into) const;

    ///
    /// Compares with the end sentinel.
    ///
    /// @param c Cursor to compare
    /// @return True if the cursor is past its end
    ///
    friend bool operator==(const time_scaled_cursor& c, std::default_sentinel_t) noexcept {
        return c.inner_ == std::default_sentinel;
    }

   private:
    Inner inner_;
    double rate_;
    trajectory::seconds time_{0.0};
};

template <trajectory_details::sampling_cursor<struct trajectory::sample> Inner>
time_scaled_cursor<Inner>::time_scaled_cursor(Inner inner, double rate) : inner_{std::move(inner)}, rate_{rate} {
    if (std::isnan(rate_) || rate_ <= 0.0 || rate_ > 1.0) {
        throw std::invalid_argument{"time_scaled_cursor: rate must be in (0, 1]"};
    }
    inner_.seek(trajectory::seconds{0.0});
}

template <trajectory_details::sampling_cursor<struct trajectory::sample> Inner>
trajectory::seconds time_scaled_cursor<Inner>::time() const noexcept {
    return time_;
}

template <trajectory_details::sampling_cursor<struct trajectory::sample> Inner>
trajectory::seconds time_scaled_cursor<Inner>::duration() const noexcept {
    return inner_.duration() / rate_;
}

template <trajectory_details::sampling_cursor<struct trajectory::sample> Inner>
double time_scaled_cursor<Inner>::rate() const noexcept {
    return rate_;
}

template <trajectory_details::sampling_cursor<struct trajectory::sample> Inner>
const Inner& time_scaled_cursor<Inner>::inner() const noexcept {
    return inner_;
}

template <trajectory_details::sampling_cursor<struct trajectory::sample> Inner>
time_scaled_cursor<Inner>& time_scaled_cursor<Inner>::seek(trajectory::seconds t) {
    time_ = t;

    // Dividing the inner duration by the rate and multiplying back need not reproduce it, so the
    // end of this clock is mapped onto the inner end explicitly. Going through the product could
    // land a hair past the inner end, where the inner cursor reads as exhausted, or a hair short of
    // it, where the final sample misses the endpoint. The same rounding can push an interior time
    // past the inner end, so interior times are clamped to it.
    const auto end = duration();
    if (t > end) {
        inner_.seek(trajectory::seconds{std::numeric_limits<double>::infinity()});
    } else if (t == end) {
        inner_.seek(inner_.duration());
    } else {
        inner_.seek(std::min(t * rate_, inner_.duration()));
    }
    return *this;
}

template <trajectory_details::sampling_cursor<struct trajectory::sample> Inner>
struct trajectory::sample time_scaled_cursor<Inner>::sample() const {
    struct trajectory::sample out;
    sample(out);
    return out;
}

template <trajectory_details::sampling_cursor<struct trajectory::sample> Inner>
void time_scaled_cursor<Inner>::sample(struct trajectory::sample& into) const {
    inner_.sample(into);
    into.time = time_;
    into.velocity *= rate_;
    into.acceleration *= rate_ * rate_;
}

static_assert(trajectory_details::sampling_cursor<time_scaled_cursor<>, struct trajectory::sample>);

}  // namespace viam::trajex::totg
