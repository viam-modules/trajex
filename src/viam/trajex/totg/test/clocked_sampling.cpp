// Tests for sampling a trajectory on a fixed clock: the time-scaling cursor, and the cursor and
// sampler pair that clocked_sampling_for builds from it.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <limits>
#include <vector>

#include <viam/trajex/totg/clocked_sampling.hpp>
#include <viam/trajex/totg/path.hpp>
#include <viam/trajex/totg/time_scaled_cursor.hpp>
#include <viam/trajex/totg/trajectory.hpp>
#include <viam/trajex/totg/uniform_sampler.hpp>
#include <viam/trajex/types/hertz.hpp>
#include <viam/trajex/types/xt.hpp>

#include <boost/test/unit_test.hpp>

namespace {

using viam::trajex::xmatrix;
using viam::trajex::totg::clocked_sampling_for;
using viam::trajex::totg::path;
using viam::trajex::totg::time_scaled_cursor;
using viam::trajex::totg::trajectory;
using viam::trajex::types::hertz;

// Unit joint limits, so that a joint's acceleration bound is one and checks against it read as
// plain ratios.
trajectory build_time_optimal_trajectory(const xmatrix<>& waypoints) {
    const trajectory::options opts{.max_velocity = xt::ones<double>({3}), .max_acceleration = xt::ones<double>({3})};
    return trajectory::create(path::create(waypoints), opts);
}

trajectory build_time_optimal_trajectory() {
    return build_time_optimal_trajectory(xmatrix<>{{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, 1.0, 0.5}});
}

// Target durations as multiples of the trajectory's own: full speed, the ten-to-eleven-second
// case, and a deep slowdown.
constexpr std::array k_stretches{1.0, 1.1, 4.0};

constexpr double k_frequency = 100.0;

}  // namespace

BOOST_AUTO_TEST_SUITE(clocked_sampling_tests)

BOOST_AUTO_TEST_CASE(samples_one_period_apart_from_start_to_end) {
    const trajectory traj = build_time_optimal_trajectory();
    const double period = 1.0 / k_frequency;

    for (const double stretch : k_stretches) {
        BOOST_TEST_CONTEXT("stretch " << stretch) {
            const auto target = traj.duration() * stretch;
            auto [cursor, sampler] = clocked_sampling_for(traj, hertz{k_frequency}, target);

            const auto ticks = static_cast<std::size_t>(std::ceil(target.count() * k_frequency));
            BOOST_REQUIRE_EQUAL(sampler.remaining(), ticks + 1);

            struct trajectory::sample sample;
            std::size_t tick = 0;
            while (sampler.advance(cursor)) {
                cursor.sample(sample);
                BOOST_CHECK_SMALL(sample.time.count() - (static_cast<double>(tick) * period), 1e-9);
                if (tick == 0) {
                    BOOST_CHECK_EQUAL(sample.time.count(), 0.0);
                    BOOST_CHECK_EQUAL(cursor.inner().time().count(), 0.0);
                }
                if (tick == ticks) {
                    // The last sample is on the trajectory's endpoint exactly, on the tick that
                    // ends the requested duration rounded up to whole ticks.
                    BOOST_CHECK_EQUAL(cursor.inner().time().count(), traj.duration().count());
                    BOOST_CHECK_EQUAL(sample.s, traj.path().length());
                    BOOST_CHECK_GE(static_cast<double>(ticks) * period, target.count() * (1.0 - 1e-12));
                    BOOST_CHECK_LT(static_cast<double>(ticks) * period, target.count() + period);
                }
                ++tick;
            }
            BOOST_CHECK_EQUAL(tick, ticks + 1);
            BOOST_CHECK_LE(cursor.rate(), (1.0 / stretch) * (1.0 + 1e-12));
        }
    }
}

BOOST_AUTO_TEST_CASE(equal_target_durations_give_equal_tick_counts) {
    const trajectory longer = build_time_optimal_trajectory();
    const trajectory shorter = build_time_optimal_trajectory(xmatrix<>{{0.0, 0.0, 0.0}, {0.5, 0.2, 0.0}});
    BOOST_REQUIRE_LT(shorter.duration(), longer.duration());

    // Both arms finish when the longer one would at full speed.
    const auto target = std::max(longer.duration(), shorter.duration());
    auto longer_sampling = clocked_sampling_for(longer, hertz{k_frequency}, target);
    auto shorter_sampling = clocked_sampling_for(shorter, hertz{k_frequency}, target);

    BOOST_CHECK_EQUAL(longer_sampling.sampler.remaining(), shorter_sampling.sampler.remaining());
    BOOST_CHECK_LE(longer_sampling.cursor.rate(), 1.0);
    BOOST_CHECK_LT(shorter_sampling.cursor.rate(), longer_sampling.cursor.rate());

    std::vector<double> longer_times;
    for (const auto& s : longer_sampling.samples()) {
        longer_times.push_back(s.time.count());
    }
    std::vector<double> shorter_times;
    for (const auto& s : shorter_sampling.samples()) {
        shorter_times.push_back(s.time.count());
    }
    BOOST_REQUIRE_EQUAL(longer_times.size(), shorter_times.size());
    for (std::size_t k = 0; k != longer_times.size(); ++k) {
        BOOST_CHECK_SMALL(longer_times[k] - shorter_times[k], 1e-9);
    }
}

BOOST_AUTO_TEST_CASE(time_scaled_cursor_applies_the_chain_rule) {
    const trajectory traj = build_time_optimal_trajectory();
    const double rate = 0.7;

    time_scaled_cursor<> scaled{traj.create_cursor(), rate};
    auto reference = traj.create_cursor();

    BOOST_CHECK_CLOSE(scaled.duration().count(), traj.duration().count() / rate, 1e-12);

    const std::size_t steps = 50;
    for (std::size_t k = 0; k <= steps; ++k) {
        const auto t = scaled.duration() * (static_cast<double>(k) / static_cast<double>(steps));
        scaled.seek(t);
        reference.seek(scaled.inner().time());

        const auto got = scaled.sample();
        const auto expected = reference.sample();

        BOOST_CHECK_EQUAL(got.time.count(), t.count());
        BOOST_CHECK_EQUAL(got.s, expected.s);
        for (std::size_t i = 0; i != expected.configuration.size(); ++i) {
            BOOST_CHECK_EQUAL(got.configuration(i), expected.configuration(i));
            BOOST_CHECK_SMALL(got.velocity(i) - (rate * expected.velocity(i)), 1e-12);
            BOOST_CHECK_SMALL(got.acceleration(i) - (rate * rate * expected.acceleration(i)), 1e-12);
        }
    }

    scaled.seek(scaled.duration() + trajectory::seconds{1e-6});
    BOOST_CHECK(scaled == std::default_sentinel);
}

BOOST_AUTO_TEST_CASE(clocked_motion_matches_reported_velocity_and_respects_limits) {
    const trajectory traj = build_time_optimal_trajectory();
    const double period = 1.0 / k_frequency;

    for (const double stretch : k_stretches) {
        BOOST_TEST_CONTEXT("stretch " << stretch) {
            const auto sampling = clocked_sampling_for(traj, hertz{k_frequency}, traj.duration() * stretch);
            const double rate = sampling.cursor.rate();

            std::vector<struct trajectory::sample> samples;
            for (const auto& s : sampling.samples()) {
                samples.push_back(s);
            }

            // Played one sample per period, the positions are uniform-tick samples of the slowed
            // trajectory, whose acceleration is bounded by `rate^2` times the unit limit. A central
            // difference is then within `period * rate^2 / 2` of the true velocity, and a second
            // difference, being a weighted average of the acceleration, is within the bound itself.
            // The bound is widened by 1% for the integrator's own small overshoot, and the velocity
            // check allows twice the central difference's error.
            const double acceleration_bound = rate * rate * 1.01;
            for (std::size_t k = 1; k + 1 < samples.size(); ++k) {
                for (std::size_t i = 0; i != samples[k].configuration.size(); ++i) {
                    const double q0 = samples[k - 1].configuration(i);
                    const double q1 = samples[k].configuration(i);
                    const double q2 = samples[k + 1].configuration(i);
                    BOOST_CHECK_SMALL(((q2 - q0) / (2.0 * period)) - samples[k].velocity(i), period * acceleration_bound);
                    BOOST_CHECK_LE(std::abs((q2 - (2.0 * q1) + q0) / (period * period)), acceleration_bound);
                }
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(advancing_and_sampling_the_cursor_matches_the_range) {
    const trajectory traj = build_time_optimal_trajectory();
    const auto target = traj.duration() * 1.1;

    // The scaling lives in the cursor, so a caller driving the sampler by hand and sampling the
    // cursor sees exactly what the range yields.
    auto [cursor, sampler] = clocked_sampling_for(traj, hertz{k_frequency}, target);
    const auto ranged = clocked_sampling_for(traj, hertz{k_frequency}, target);

    struct trajectory::sample by_hand;
    for (const auto& s : ranged.samples()) {
        BOOST_REQUIRE(sampler.advance(cursor));
        cursor.sample(by_hand);
        BOOST_CHECK_EQUAL(by_hand.time.count(), s.time.count());
        for (std::size_t i = 0; i != s.velocity.size(); ++i) {
            BOOST_CHECK_EQUAL(by_hand.configuration(i), s.configuration(i));
            BOOST_CHECK_EQUAL(by_hand.velocity(i), s.velocity(i));
            BOOST_CHECK_EQUAL(by_hand.acceleration(i), s.acceleration(i));
        }
    }
    BOOST_CHECK(!sampler.advance(cursor));
}

BOOST_AUTO_TEST_CASE(range_reports_its_size) {
    const trajectory traj = build_time_optimal_trajectory();
    const auto sampling = clocked_sampling_for(traj, hertz{k_frequency}, traj.duration() * 1.1);
    const auto expected = static_cast<std::ptrdiff_t>(sampling.sampler.remaining());

    auto range = sampling.samples();
    BOOST_CHECK_EQUAL(std::default_sentinel - range.begin(), expected);
}

BOOST_AUTO_TEST_CASE(rejects_invalid_requests) {
    const trajectory traj = build_time_optimal_trajectory();
    const auto too_short = traj.duration() * 0.99;
    const auto nan = trajectory::seconds{std::numeric_limits<double>::quiet_NaN()};
    const auto inf = trajectory::seconds{std::numeric_limits<double>::infinity()};

    BOOST_CHECK_THROW(clocked_sampling_for(traj, hertz{k_frequency}, too_short), std::invalid_argument);
    BOOST_CHECK_THROW(clocked_sampling_for(traj, hertz{k_frequency}, nan), std::invalid_argument);
    BOOST_CHECK_THROW(clocked_sampling_for(traj, hertz{k_frequency}, inf), std::invalid_argument);
    BOOST_CHECK_THROW(clocked_sampling_for(traj, hertz{0.0}), std::invalid_argument);

    for (const double rate : {0.0, -0.5, 1.5, std::numeric_limits<double>::quiet_NaN()}) {
        BOOST_TEST_CONTEXT("rate " << rate) {
            BOOST_CHECK_THROW((time_scaled_cursor<>{traj.create_cursor(), rate}), std::invalid_argument);
        }
    }
}

BOOST_AUTO_TEST_SUITE_END()
