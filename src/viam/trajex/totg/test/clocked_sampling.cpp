// Clocked sampling tests: time_scaled_cursor and clocked_sampling_for

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <limits>
#include <utility>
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

// Every joint gets unit limits, so checks against the acceleration bound read as plain ratios.
trajectory build_time_optimal_trajectory(const xmatrix<>& waypoints) {
    const trajectory::options opts{.max_velocity = xt::ones<double>({3}), .max_acceleration = xt::ones<double>({3})};
    return trajectory::create(path::create(waypoints), opts);
}

trajectory build_time_optimal_trajectory() {
    return build_time_optimal_trajectory(xmatrix<>{{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, 1.0, 0.5}});
}

// A rest-to-rest move of one joint, for tests that need a trajectory shorter than some bound.
trajectory build_single_joint_move(double distance) {
    return build_time_optimal_trajectory(xmatrix<>{{0.0, 0.0, 0.0}, {distance, 0.0, 0.0}});
}

// Trajectories with many unrelated durations, for properties that depend on how a particular
// duration happens to round.
std::vector<trajectory> build_trajectories_of_assorted_durations() {
    std::vector<trajectory> trajectories;
    for (std::size_t k = 0; k != 40; ++k) {
        const double d = 0.1 + (0.0973 * static_cast<double>(k));
        trajectories.push_back(build_time_optimal_trajectory(xmatrix<>{{0.0, 0.0, 0.0}, {d, 0.0, 0.0}, {d, 0.5 * d, 0.25 * d}}));
    }
    return trajectories;
}

// Target durations as multiples of the trajectory's own, from full speed to a deep slowdown.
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
                    // The last sample lands exactly on the trajectory's end, on the first tick at
                    // or after the target duration.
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
    BOOST_REQUIRE_LT(shorter.duration().count(), longer.duration().count());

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

            // Played one per period, the positions are uniform-tick samples of the slowed
            // trajectory, whose acceleration is bounded by `rate^2`. A second difference is a
            // weighted average of that acceleration, so it stays within the same bound. A central
            // difference is within `period * rate^2 / 2` of the true velocity, and we allow twice
            // that. The 1% widening covers the integrator's own small overshoot.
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

BOOST_AUTO_TEST_CASE(rejects_a_target_with_more_ticks_than_can_be_counted) {
    const trajectory traj = build_time_optimal_trajectory();
    BOOST_CHECK_THROW(clocked_sampling_for(traj, hertz{k_frequency}, trajectory::seconds{1e300}), std::invalid_argument);
}

BOOST_AUTO_TEST_CASE(round_targets_get_the_tick_count_they_name) {
    // For each of these targets, `D * f` lands a rounding error above a whole number, such as
    // 110.00000000000001 for 1.1 s at 100 Hz, and must not round up to an extra tick.
    const trajectory traj = build_single_joint_move(1e-3);
    BOOST_REQUIRE_LT(traj.duration().count(), 0.07);

    for (const auto& [target, ticks] : std::array<std::pair<double, std::size_t>, 3>{{{0.07, 7}, {1.1, 110}, {2.2, 220}}}) {
        BOOST_TEST_CONTEXT("target " << target) {
            const auto sampling = clocked_sampling_for(traj, hertz{k_frequency}, trajectory::seconds{target});
            BOOST_CHECK_EQUAL(sampling.sampler.remaining(), ticks + 1);
        }
    }

    // A target genuinely past a whole number of ticks still rounds up.
    const auto past = clocked_sampling_for(traj, hertz{k_frequency}, trajectory::seconds{1.1 + 1e-9});
    BOOST_CHECK_EQUAL(past.sampler.remaining(), 112U);
}

BOOST_AUTO_TEST_CASE(a_target_a_rounding_error_short_of_the_trajectory_is_its_duration) {
    const trajectory traj = build_time_optimal_trajectory();
    const auto full = clocked_sampling_for(traj, hertz{k_frequency});

    const auto barely_short = trajectory::seconds{std::nextafter(traj.duration().count(), 0.0)};
    const auto sampling = clocked_sampling_for(traj, hertz{k_frequency}, barely_short);
    BOOST_CHECK_EQUAL(sampling.sampler.remaining(), full.sampler.remaining());

    BOOST_CHECK_THROW(clocked_sampling_for(traj, hertz{k_frequency}, traj.duration() * (1.0 - 1e-9)), std::invalid_argument);
}

BOOST_AUTO_TEST_CASE(the_last_tick_is_exactly_whole_ticks_from_the_start) {
    // The last sample's time must be exactly `n / f`, so that trajectories sampled to a common
    // target end on bitwise-equal times, and so that a caller seeking the cursor to its last tick
    // reaches the trajectory's end rather than running off it.
    for (const auto& traj : build_trajectories_of_assorted_durations()) {
        for (const auto target : {traj.duration(), std::max(traj.duration(), trajectory::seconds{2.5000001})}) {
            BOOST_TEST_CONTEXT("duration " << traj.duration().count() << ", target " << target.count()) {
                auto sampling = clocked_sampling_for(traj, hertz{k_frequency}, target);
                const double last_tick = static_cast<double>(sampling.sampler.remaining() - 1) / k_frequency;

                double last_time = -1.0;
                for (const auto& s : sampling.samples()) {
                    last_time = s.time.count();
                }
                BOOST_CHECK_EQUAL(last_time, last_tick);

                sampling.cursor.seek(trajectory::seconds{last_tick});
                BOOST_REQUIRE(sampling.cursor != std::default_sentinel);
                BOOST_CHECK_EQUAL(sampling.cursor.inner().time().count(), traj.duration().count());
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(seeking_just_short_of_the_end_stays_on_the_trajectory) {
    // A time just short of the end can map past the inner cursor's end after rounding, and must be
    // held to it rather than run off.
    for (const auto& traj : build_trajectories_of_assorted_durations()) {
        BOOST_TEST_CONTEXT("duration " << traj.duration().count()) {
            auto sampling = clocked_sampling_for(traj, hertz{k_frequency});
            sampling.cursor.seek(trajectory::seconds{std::nextafter(sampling.cursor.duration().count(), 0.0)});
            BOOST_REQUIRE(sampling.cursor != std::default_sentinel);
            BOOST_CHECK_LE(sampling.cursor.inner().time().count(), traj.duration().count());
            BOOST_CHECK_NO_THROW(sampling.cursor.sample());
        }
    }
}

BOOST_AUTO_TEST_CASE(default_target_is_the_trajectory_at_full_speed) {
    const trajectory traj = build_time_optimal_trajectory();
    const double period = 1.0 / k_frequency;
    const auto sampling = clocked_sampling_for(traj, hertz{k_frequency});

    const double end = static_cast<double>(sampling.sampler.remaining() - 1) * period;
    BOOST_CHECK_GE(end, traj.duration().count() * (1.0 - 1e-12));
    BOOST_CHECK_LT(end, traj.duration().count() + period);
    BOOST_CHECK_LE(sampling.cursor.rate(), 1.0);
    BOOST_CHECK_GT(sampling.cursor.rate(), 1.0 - (period / traj.duration().count()));
}

BOOST_AUTO_TEST_CASE(a_trajectory_shorter_than_a_period_takes_one_tick) {
    // A slow clock rather than a tiny move, since TOTG itself fails on moves much smaller than this.
    constexpr double k_slow_frequency = 10.0;
    const trajectory traj = build_single_joint_move(1e-3);
    BOOST_REQUIRE_LT(traj.duration().count(), 1.0 / k_slow_frequency);

    std::vector<struct trajectory::sample> samples;
    for (const auto& s : clocked_sampling_for(traj, hertz{k_slow_frequency}).samples()) {
        samples.push_back(s);
    }
    BOOST_REQUIRE_EQUAL(samples.size(), 2U);
    BOOST_CHECK_EQUAL(samples[0].time.count(), 0.0);
    BOOST_CHECK_SMALL(samples[1].time.count() - (1.0 / k_slow_frequency), 1e-15);
    BOOST_CHECK_EQUAL(samples[0].configuration(0), 0.0);
    BOOST_CHECK_EQUAL(samples[1].configuration(0), 1e-3);
}

BOOST_AUTO_TEST_CASE(nested_time_scaled_cursors_compose_their_rates) {
    const trajectory traj = build_time_optimal_trajectory();
    time_scaled_cursor<time_scaled_cursor<>> nested{time_scaled_cursor<>{traj.create_cursor(), 0.8}, 0.5};
    time_scaled_cursor<> flat{traj.create_cursor(), 0.4};
    BOOST_CHECK_CLOSE(nested.duration().count(), flat.duration().count(), 1e-10);

    const std::size_t steps = 50;
    for (std::size_t k = 0; k < steps; ++k) {
        const auto t = flat.duration() * (static_cast<double>(k) / static_cast<double>(steps));
        nested.seek(t);
        flat.seek(t);
        const auto got = nested.sample();
        const auto expected = flat.sample();

        BOOST_CHECK_EQUAL(got.time.count(), t.count());
        for (std::size_t i = 0; i != expected.configuration.size(); ++i) {
            BOOST_CHECK_SMALL(got.configuration(i) - expected.configuration(i), 1e-12);
            BOOST_CHECK_SMALL(got.velocity(i) - expected.velocity(i), 1e-12);
            BOOST_CHECK_SMALL(got.acceleration(i) - expected.acceleration(i), 1e-12);
        }
    }
}

BOOST_AUTO_TEST_CASE(end_ticks_respect_limits_with_the_ends_held) {
    // A clocked arm holds the first pose before the first tick and the last pose after the last, so
    // the second differences at the end ticks are taken against those held poses. The trajectory is
    // at rest at both ends, so holding them keeps velocity continuous and the bound still applies.
    const trajectory traj = build_time_optimal_trajectory();
    const double period = 1.0 / k_frequency;

    for (const double stretch : k_stretches) {
        BOOST_TEST_CONTEXT("stretch " << stretch) {
            const auto sampling = clocked_sampling_for(traj, hertz{k_frequency}, traj.duration() * stretch);
            const double acceleration_bound = sampling.cursor.rate() * sampling.cursor.rate() * 1.01;

            std::vector<struct trajectory::sample> samples;
            for (const auto& s : sampling.samples()) {
                samples.push_back(s);
            }
            const auto& first = samples.front().configuration;
            const auto& second = samples[1].configuration;
            const auto& penultimate = samples[samples.size() - 2].configuration;
            const auto& last = samples.back().configuration;
            for (std::size_t i = 0; i != first.size(); ++i) {
                BOOST_CHECK_LE(std::abs((second(i) - first(i)) / (period * period)), acceleration_bound);
                BOOST_CHECK_LE(std::abs((penultimate(i) - last(i)) / (period * period)), acceleration_bound);
            }
        }
    }
}

BOOST_AUTO_TEST_SUITE_END()
