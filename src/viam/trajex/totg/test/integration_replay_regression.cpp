#include <exception>
#include <filesystem>
#include <fstream>
#include <string>

#include <json/json.h>

#include <boost/test/unit_test.hpp>

#include <viam/trajex/totg/path.hpp>
#include <viam/trajex/totg/test/test_utils.hpp>
#include <viam/trajex/totg/tools/replay.hpp>
#include <viam/trajex/totg/trajectory.hpp>
#include <viam/trajex/types/angles.hpp>
#include <viam/trajex/types/arc_length.hpp>
#include <viam/trajex/types/xt.hpp>

namespace {

using namespace viam::trajex::totg;
using namespace viam::trajex::totg::test;
using viam::trajex::xmatrix;
using viam::trajex::xvector;

}  // namespace

namespace {

// Replays a captured trajectory generation request and validates the resulting trajectory.
// Each caller names only the categories it overrides. The overrides record the current numerical
// quality of each captured scenario. A criterion fails when its override goes stale in either direction.
void generate_trajectory_from_replay_file(const std::string& filename, const validation_tolerances& tolerances = {}) {
    auto planner = viam::trajex::totg::replay_planner::create(std::filesystem::path(VIAM_TRAJEX_TEST_DATA_DIR) / filename);

    auto outcome = planner.execute([](const auto&, auto tx, const auto&) { return tx; });

    // The planner captures whatever killed the run in `outcome.error`. Reporting only that
    // generation failed discards the one thing a reader of the failure needs.
    if (!outcome.receiver.has_value()) {
        std::string reason = "no exception was captured";
        if (outcome.error) {
            try {
                std::rethrow_exception(outcome.error);
            } catch (const std::exception& e) {
                reason = e.what();
            } catch (...) {
                reason = "non-std exception";
            }
        }
        BOOST_FAIL("trajectory generation failed: " << reason);
    }
    BOOST_REQUIRE(outcome.receiver->traj.has_value());

    const trajectory& traj = *outcome.receiver->traj;
    BOOST_REQUIRE(outcome.receiver->waypoints.has_value());
    validate_path_quality(traj.path(), *outcome.receiver->waypoints, planner.path_options());

    validate_trajectory_invariants(traj, tolerances);

    const struct trajectory::options& opts = traj.get_options();
    const auto& chain = planner.get_config().kinematics_chain;
    validate_joint_kinematics(traj, opts.max_velocity, opts.max_acceleration, tolerances, chain ? &*chain : nullptr);
}

}  // namespace

BOOST_AUTO_TEST_SUITE(replay_regression_tests)

BOOST_AUTO_TEST_CASE(gp12_backward_integration_exceeded_limit_curve) {
    // TODO(RSDK-13890): Remove these required tolerances.
    generate_trajectory_from_replay_file(
        "gp12_backward_integration_exceeded-20260305.trajex-totg-replay.json",
        {.phase_plane_point_velocity = {.desired = k_default_validation_tolerance_percent,
                                        .required = {{.percent = 2.42, .violations = 2}}},
         .phase_plane_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                      .required = {{.percent = 217, .violations = 29}}},
         .phase_plane_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                                    .required = {{.percent = 2010, .violations = 9585}}},
         .joint_sample_acceleration = {.desired = k_default_validation_tolerance_percent,
                                       .required = {{.percent = 30.6, .violations = 10363}}},
         .joint_sample_finite_difference_acceleration = {.desired = k_default_validation_tolerance_percent,
                                                         .required = {{.percent = 22.5, .violations = 9465}}},
         .joint_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                .required = {{.percent = 3.85, .violations = 14}}},
         .joint_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                              .required = {{.percent = 40.3, .violations = 9363}}}});
}

BOOST_AUTO_TEST_CASE(gp12_splice_point_infeasible_acceleration) {
    // TODO(RSDK-13890): Remove these required tolerances.
    generate_trajectory_from_replay_file(
        "gp12_splice_point_infeasible-20260305.trajex-totg-replay.json",
        {.phase_plane_point_velocity = {.desired = k_default_validation_tolerance_percent,
                                        .required = {{.percent = 20.3, .violations = 2}}},
         .phase_plane_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                      .required = {{.percent = 170, .violations = 25}}},
         .phase_plane_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                                    .required = {{.percent = 344, .violations = 13412}}},
         .joint_sample_acceleration = {.desired = k_default_validation_tolerance_percent,
                                       .required = {{.percent = 53.9, .violations = 12822}}},
         .joint_sample_finite_difference_acceleration = {.desired = k_default_validation_tolerance_percent,
                                                         .required = {{.percent = 41, .violations = 10996}}},
         .joint_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                .required = {{.percent = 7.3, .violations = 21}}},
         .joint_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                              .required = {{.percent = 66.3, .violations = 13350}}}});
}

BOOST_AUTO_TEST_CASE(lab_sander_05072026_backward_integration_exceeded_limit_curve) {
    // TODO(RSDK-13890): Remove these required tolerances.
    generate_trajectory_from_replay_file(
        "lab_sander_backward_integration_exceeded-20260507.trajex-totg-replay.json",
        {.phase_plane_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                      .required = {{.percent = 55.2, .violations = 23}}},
         .phase_plane_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                                    .required = {{.percent = 159, .violations = 2961}}},
         .joint_sample_acceleration = {.desired = k_default_validation_tolerance_percent,
                                       .required = {{.percent = 75.1, .violations = 4483}}},
         .joint_sample_finite_difference_acceleration = {.desired = k_default_validation_tolerance_percent,
                                                         .required = {{.percent = 51.9, .violations = 3897}}},
         .joint_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                .required = {{.percent = 2.15, .violations = 7}}},
         .joint_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                              .required = {{.percent = 81.3, .violations = 4339}}}});
}

// Regression test for a forward-integration numerical artifact: when the breach bisection collapses
// the next point onto the current point, delta_s falls to the floating-point noise floor while
// staying nonzero, so the finite-difference s_ddot = delta_s_dot / dt divides one noise-floor
// quantity by another and stamps a spurious arc acceleration of arbitrary magnitude on that point.
// The underlying motion stays feasible (s and s_dot are continuous, and the next step restamps the
// same point with a valid acceleration), so every integration point's s_ddot must lie within its
// feasible [s_ddot_min, s_ddot_max] band. The phase-plane acceleration-bound check inside
// validate_trajectory_invariants guards this: the replayed gp12 move stamped twenty points whose
// s_ddot exceeded the band by two or more orders of magnitude, far beyond the tolerance below.
// The noise-floor steps came from ULP-scale linear segments between blends, which path construction
// no longer emits.
BOOST_AUTO_TEST_CASE(gp12_forward_step_sddot_within_acceleration_bounds) {
    // TODO(RSDK-13890): Remove these required tolerances.
    generate_trajectory_from_replay_file(
        "gp12_forward_step_sddot_exceeds_bounds-20260624.trajex-totg-replay.json",
        {.phase_plane_point_velocity = {.desired = 0.001},
         .phase_plane_point_acceleration_departure = {.desired = 0.001},
         .phase_plane_point_acceleration_arrival = {.desired = 0.001, .required = {{.percent = 0.154, .violations = 1138}}},
         .phase_plane_step_position_consistency = {.desired = 0.001},
         .phase_plane_step_velocity_consistency = {.desired = 0.001},
         .joint_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                              .required = {{.percent = 0.101, .violations = 7}}}});
}

BOOST_AUTO_TEST_CASE(vik_182_forward_integration_acc_natural_escape_stall) {
    // Reproducer for a production hang in which forward integration entered an
    // unbounded loop after the limit-hit bisection collapsed next_point onto
    // current_point and the acceleration-curve "natural escape" classification
    // returned nullopt without committing the breach. Tripwire for any future
    // change that resurrects that path.
    //
    // TODO(RSDK-13890): Remove these required tolerances.
    generate_trajectory_from_replay_file(
        "VIK-182-stall.trajex-totg-replay.json",
        {.phase_plane_point_velocity = {.desired = k_default_validation_tolerance_percent,
                                        .required = {{.percent = 28.8, .violations = 9}}},
         .phase_plane_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                      .required = {{.percent = 170, .violations = 40}}},
         .phase_plane_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                                    .required = {{.percent = 533, .violations = 8464}}},
         .joint_sample_acceleration = {.desired = k_default_validation_tolerance_percent,
                                       .required = {{.percent = 84.4, .violations = 11263}}},
         .joint_sample_finite_difference_acceleration = {.desired = k_default_validation_tolerance_percent,
                                                         .required = {{.percent = 64.1, .violations = 11292}}},
         .joint_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                .required = {{.percent = 24.4, .violations = 16}}},
         .joint_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                              .required = {{.percent = 91, .violations = 8022}}}});
}

// The same check as tcp_limits_tests/terminal_acceleration_finite_and_sampleable_at_exact_duration,
// on the gp12 chain with a 0.5 m/s cap and a field record, so the property is also held on a real
// arm. Like that test it was written for RSDK-13338 and never reproduced the failure. RSDK-14959,
// whose reproducer follows, fixed what is likely the same cause. The record predates TCP options
// (schema v1), so the test applies the cap to the gp12 chain itself.
BOOST_AUTO_TEST_CASE(gp12_tcp_terminal_acceleration_sentinel_sample) {
    std::ifstream in(std::filesystem::path(VIAM_TRAJEX_TEST_DATA_DIR) /
                     "gp12_tcp_terminal_nan_acceleration-20260612.trajex-totg-replay.json");
    BOOST_REQUIRE(in.good());
    Json::Value root;
    const Json::CharReaderBuilder reader;
    std::string errs;
    BOOST_REQUIRE_MESSAGE(Json::parseFromStream(reader, in, &root, &errs), errs);

    const auto dof = root["max_velocity_vec_rads_per_sec"].size();
    xvector<> max_velocity = xt::zeros<double>({static_cast<std::size_t>(dof)});
    xvector<> max_acceleration = xt::zeros<double>({static_cast<std::size_t>(dof)});
    for (Json::ArrayIndex i = 0; i < dof; ++i) {
        max_velocity(i) = root["max_velocity_vec_rads_per_sec"][i].asDouble();
        max_acceleration(i) = root["max_acceleration_vec_rads_per_sec2"][i].asDouble();
    }
    const auto& wps = root["waypoints_rads"];
    xmatrix<> waypoints = xt::zeros<double>({static_cast<std::size_t>(wps.size()), static_cast<std::size_t>(dof)});
    for (Json::ArrayIndex i = 0; i < wps.size(); ++i) {
        for (Json::ArrayIndex j = 0; j < dof; ++j) {
            waypoints(i, static_cast<std::size_t>(j)) = wps[i][j].asDouble();
        }
    }

    auto p = path::create(waypoints, path::options{}.set_max_blend_deviation(root["path_tolerance_delta_rads"].asDouble()));
    trajectory::options opt{.max_velocity = max_velocity, .max_acceleration = max_acceleration};
    opt.tcp = trajectory::tcp_limits::from(test::gp12_chain(), 0.5);

    const auto traj = trajectory::create(std::move(p), std::move(opt));
    BOOST_CHECK(std::isfinite(static_cast<double>(traj.get_integration_points().back().s_ddot)));
    BOOST_CHECK_NO_THROW(static_cast<void>(traj.create_cursor().seek(traj.duration()).sample()));
}

// This reproduces RSDK-14959, the failure the two tests above check for, with joint limits only.
// A UR5e reported "Cannot query cursor at sentinel position" on a short, densely spaced straight
// move. The universal-robots module puts the measured joint position ahead of the caller's
// waypoints and deduplicates at 1e-3 rad. That drops the caller's first waypoint, so the path it
// built started a little off the recorded one. This record is the field record with its first
// waypoint moved by less than that tolerance. Of 1500 random such starts, it was the only one to
// leave a NaN s_ddot on the terminal integration point. Sampling at exactly the duration
// interpolates from that point with dt == 0. A NaN there gets through the arc length clamp and
// seeks the path cursor to its sentinel.
BOOST_AUTO_TEST_CASE(RSDK_14959_ur5e_unstraighten_terminal_nan_acceleration) {
    generate_trajectory_from_replay_file("ur5e_unstraighten_terminal_nan_acceleration-20261119.trajex-totg-replay.json");
}

// Every integration point's s_ddot must lie within its feasible [s_ddot_min, s_ddot_max] band. Path
// construction for this gp12 move (1.2 m/s TCP cap) used to emit linear segments exactly one ULP long
// between blends. Stepping across one gave a dt on the order of 1e-16, so the finite difference
// s_ddot = delta_s_dot / dt divided rounding residue by a noise-floor dt and stamped an acceleration
// in the thousands. s and s_dot stayed continuous, so only the stamped acceleration was wrong.
BOOST_AUTO_TEST_CASE(gp12_forward_truncated_step_sddot_within_bounds) {
    auto planner = viam::trajex::totg::replay_planner::create(std::filesystem::path(VIAM_TRAJEX_TEST_DATA_DIR) /
                                                              "gp12_forward_truncated_step_sddot_spike-20260623.trajex-totg-replay.json");
    auto outcome = planner.execute([](const auto&, auto tx, const auto&) { return tx; });
    BOOST_REQUIRE(outcome.receiver.has_value());
    BOOST_REQUIRE(outcome.receiver->traj.has_value());
    const auto& traj = *outcome.receiver->traj;

    auto cursor = traj.path().create_cursor();
    const auto& points = traj.get_integration_points();
    BOOST_REQUIRE(!points.empty());

    std::size_t worst_index = 0;
    double worst_excess = 0.0;
    double worst_value = 0.0;
    for (std::size_t i = 0; i < points.size(); ++i) {
        const double s_ddot = static_cast<double>(points[i].s_ddot);
        BOOST_REQUIRE_MESSAGE(std::isfinite(s_ddot), "non-finite s_ddot at integration point " << i);

        cursor.seek(points[i].s);
        const auto bounds = traj.get_acceleration_bounds(cursor, points[i].s_dot);
        const double lower = static_cast<double>(bounds.s_ddot_min);
        const double upper = static_cast<double>(bounds.s_ddot_max);

        // Float-level slack for riding the velocity-limit curve, where the feasible band pinches to a
        // point and the slope-following acceleration carries rounding noise.
        //
        // The relative term is 2% rather than 1% to admit one known violation. A switching point sits on
        // an arc's acceleration limit curve at the arc's end, where the next segment is a linear only
        // 2.2e-6 long. Forward integration leaves the switching point with the arc's acceleration of
        // 26.21 and spends it crossing the linear, whose band is +/-25.85, an excess of 1.4%. Before
        // interpolation along constant acceleration steps was exact, the snap to the end of the linear
        // stamped the step with about 25.91 instead and hid it.
        //
        // TODO(RSDK-12850): Restore 1% once switching point accelerations are computed on the side of the
        // boundary the trajectory departs into.
        const double tol = 1e-2 + (2e-2 * std::max(std::abs(lower), std::abs(upper)));
        const double excess = std::max({0.0, s_ddot - (upper + tol), (lower - tol) - s_ddot});
        if (excess > worst_excess) {
            worst_excess = excess;
            worst_index = i;
            worst_value = s_ddot;
        }
    }

    BOOST_CHECK_MESSAGE(worst_excess == 0.0,
                        "integration point " << worst_index << " has s_ddot=" << worst_value
                                             << " outside its feasible acceleration band by " << worst_excess);
}

BOOST_AUTO_TEST_CASE(orbsanding_3df3ece3_trajectory_generation) {
    // TODO(RSDK-13890): Remove these required tolerances.
    generate_trajectory_from_replay_file(
        "orbsanding-3df3ece3127a07f6554713f4449cc8b2_plan001_step002_work.trajex-totg-replay.json",
        {.phase_plane_point_velocity = {.desired = k_default_validation_tolerance_percent,
                                        .required = {{.percent = 2.71, .violations = 1}}},
         .phase_plane_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                      .required = {{.percent = 100, .violations = 2}}},
         .phase_plane_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                                    .required = {{.percent = 100, .violations = 40}}},
         .joint_sample_acceleration = {.desired = k_default_validation_tolerance_percent,
                                       .required = {{.percent = 15.3, .violations = 85}}},
         .joint_sample_finite_difference_acceleration = {.desired = k_default_validation_tolerance_percent,
                                                         .required = {{.percent = 11.5, .violations = 93}}},
         .joint_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                .required = {{.percent = 0.746, .violations = 1}}},
         .joint_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                              .required = {{.percent = 17.4, .violations = 42}}}});
}

BOOST_AUTO_TEST_CASE(orbsanding_462bf0f9_trajectory_generation) {
    // TODO(RSDK-13890): Remove these required tolerances.
    generate_trajectory_from_replay_file(
        "orbsanding-462bf0f94d9ebb7ccc71c6d8cd621533_plan002_step002_work.trajex-totg-replay.json",
        {.phase_plane_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                      .required = {{.percent = 4.61, .violations = 15}}},
         .phase_plane_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                                    .required = {{.percent = 199, .violations = 630}}},
         .joint_sample_acceleration = {.desired = k_default_validation_tolerance_percent,
                                       .required = {{.percent = 20.3, .violations = 1255}}},
         .joint_sample_finite_difference_acceleration = {.desired = k_default_validation_tolerance_percent,
                                                         .required = {{.percent = 15.4, .violations = 1362}}},
         .joint_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                .required = {{.percent = 4.61, .violations = 11}}},
         .joint_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                              .required = {{.percent = 23.3, .violations = 615}}}});
}

BOOST_AUTO_TEST_CASE(orbsanding_9b8bc795_trajectory_generation) {
    // TODO(RSDK-13890): Remove these required tolerances.
    generate_trajectory_from_replay_file(
        "orbsanding-9b8bc79585b192039f38325713fb7a12_plan001_step002_work.trajex-totg-replay.json",
        {.phase_plane_point_velocity = {.desired = k_default_validation_tolerance_percent,
                                        .required = {{.percent = 0.964, .violations = 1}}},
         .phase_plane_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                      .required = {{.percent = 213, .violations = 17}}},
         .phase_plane_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                                    .required = {{.percent = 221, .violations = 444}}},
         .joint_sample_acceleration = {.desired = k_default_validation_tolerance_percent,
                                       .required = {{.percent = 47.4, .violations = 801}}},
         .joint_sample_finite_difference_acceleration = {.desired = k_default_validation_tolerance_percent,
                                                         .required = {{.percent = 43.5, .violations = 834}}},
         .joint_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                .required = {{.percent = 36.6, .violations = 9}}},
         .joint_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                              .required = {{.percent = 51.7, .violations = 420}}}});
}

BOOST_AUTO_TEST_CASE(orbsanding_a40fcf17_trajectory_generation) {
    // TODO(RSDK-13890): Remove these required tolerances.
    generate_trajectory_from_replay_file(
        "orbsanding-a40fcf17e8a3bb17d6998a5cd028d736_plan001_step002_work.trajex-totg-replay.json",
        {.phase_plane_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                      .required = {{.percent = 100, .violations = 6}}},
         .phase_plane_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                                    .required = {{.percent = 147, .violations = 222}}},
         .joint_sample_acceleration = {.desired = k_default_validation_tolerance_percent,
                                       .required = {{.percent = 6.05, .violations = 392}}},
         .joint_sample_finite_difference_acceleration = {.desired = k_default_validation_tolerance_percent,
                                                         .required = {{.percent = 6.15, .violations = 422}}},
         .joint_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                .required = {{.percent = 1.33, .violations = 2}}},
         .joint_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                              .required = {{.percent = 9.37, .violations = 200}}}});
}

BOOST_AUTO_TEST_CASE(failed_trajectory_6a16b075_533248da_trajectory_generation, *boost::unit_test::disabled()) {
    generate_trajectory_from_replay_file(
        "njsanding-viam_capture_tag=6a16b0754c15ae84eb949bc3bcc4932e_533248da-ea16-4af4-92d5-7b3f31dbdf8f_arm.trajex-totg-replay.json");
}

BOOST_AUTO_TEST_CASE(failed_trajectory_c89a6776_3ce29d66_trajectory_generation) {
    // TODO(RSDK-13890): Remove these required tolerances.
    generate_trajectory_from_replay_file(
        "njsanding-viam_capture_tag=c89a6776-85f5-4fa2-9919-eb486bc953d8_3ce29d66-8fc6-44de-bb33-45811ad671b5_arm.trajex-totg-replay.json",
        {.phase_plane_point_velocity = {.desired = k_default_validation_tolerance_percent,
                                        .required = {{.percent = 1.05, .violations = 1}}},
         .phase_plane_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                      .required = {{.percent = 100, .violations = 59}}},
         .phase_plane_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                                    .required = {{.percent = 321, .violations = 15325}}},
         .joint_sample_acceleration = {.desired = k_default_validation_tolerance_percent,
                                       .required = {{.percent = 70.6, .violations = 27325}}},
         .joint_sample_finite_difference_acceleration = {.desired = k_default_validation_tolerance_percent,
                                                         .required = {{.percent = 52.2, .violations = 28908}}},
         .joint_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                .required = {{.percent = 2.7, .violations = 26}}},
         .joint_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                              .required = {{.percent = 72.1, .violations = 17361}}}});
}

BOOST_AUTO_TEST_CASE(failed_trajectory_c89a6776_4c48331e_trajectory_generation) {
    // TODO(RSDK-13890): Remove these required tolerances.
    generate_trajectory_from_replay_file(
        "njsanding-viam_capture_tag=c89a6776-85f5-4fa2-9919-eb486bc953d8_4c48331e-9871-4e06-bf93-01eacdb304dc_arm.trajex-totg-replay.json",
        {.phase_plane_point_velocity = {.desired = k_default_validation_tolerance_percent, .required = {{.percent = 4.7, .violations = 2}}},
         .phase_plane_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                      .required = {{.percent = 100, .violations = 63}}},
         .phase_plane_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                                    .required = {{.percent = 319, .violations = 18419}}},
         .joint_sample_acceleration = {.desired = k_default_validation_tolerance_percent,
                                       .required = {{.percent = 45.2, .violations = 31789}}},
         .joint_sample_finite_difference_acceleration = {.desired = k_default_validation_tolerance_percent,
                                                         .required = {{.percent = 42.6, .violations = 33396}}},
         .joint_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                .required = {{.percent = 2.72, .violations = 29}}},
         .joint_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                              .required = {{.percent = 72.1, .violations = 20398}}}});
}

BOOST_AUTO_TEST_CASE(orbsanding_1d6726c5_trajectory_generation) {
    // TODO(RSDK-13890): Remove these required tolerances.
    generate_trajectory_from_replay_file(
        "orbsanding-1d6726c5d9b8d3af076d8b0979e818c1_plan001_step002_work.trajex-totg-replay.json",
        {.phase_plane_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                      .required = {{.percent = 6.48, .violations = 7}}},
         .phase_plane_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                                    .required = {{.percent = 192, .violations = 352}}},
         .joint_sample_acceleration = {.desired = k_default_validation_tolerance_percent,
                                       .required = {{.percent = 23.8, .violations = 621}}},
         .joint_sample_finite_difference_acceleration = {.desired = k_default_validation_tolerance_percent,
                                                         .required = {{.percent = 17.7, .violations = 653}}},
         .joint_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                .required = {{.percent = 0.536, .violations = 1}}},
         .joint_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                              .required = {{.percent = 32.2, .violations = 331}}}});
}

BOOST_AUTO_TEST_CASE(orbsanding_3c08d6c4_plan002_trajectory_generation) {
    // TODO(RSDK-13890): Remove these required tolerances.
    generate_trajectory_from_replay_file(
        "orbsanding-3c08d6c43fb2f6f62fb2994307139311_plan002_step002_work.trajex-totg-replay.json",
        {.phase_plane_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                      .required = {{.percent = 1.19, .violations = 5}}},
         .phase_plane_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                                    .required = {{.percent = 140, .violations = 135}}},
         .joint_sample_acceleration = {.desired = k_default_validation_tolerance_percent,
                                       .required = {{.percent = 19.5, .violations = 249}}},
         .joint_sample_finite_difference_acceleration = {.desired = k_default_validation_tolerance_percent,
                                                         .required = {{.percent = 15.5, .violations = 252}}},
         .joint_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                              .required = {{.percent = 19.7, .violations = 132}}}});
}

BOOST_AUTO_TEST_CASE(orbsanding_3c08d6c4_plan003_trajectory_generation) {
    // TODO(RSDK-13890): Remove these required tolerances.
    generate_trajectory_from_replay_file(
        "orbsanding-3c08d6c43fb2f6f62fb2994307139311_plan003_step002_work.trajex-totg-replay.json",
        {.phase_plane_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                      .required = {{.percent = 0.244, .violations = 2}}},
         .phase_plane_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                                    .required = {{.percent = 84, .violations = 52}}},
         .joint_sample_acceleration = {.desired = k_default_validation_tolerance_percent,
                                       .required = {{.percent = 9.23, .violations = 114}}},
         .joint_sample_finite_difference_acceleration = {.desired = k_default_validation_tolerance_percent,
                                                         .required = {{.percent = 5.5, .violations = 116}}},
         .joint_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                              .required = {{.percent = 11, .violations = 62}}}});
}

// The record behind the TCP-bound benchmark, with the TCP cap binding at every integration point.
BOOST_AUTO_TEST_CASE(orbsanding_xarm850_tcp_bound_trajectory_generation) {
    // TODO(RSDK-13890): Remove these required tolerances.
    generate_trajectory_from_replay_file(
        "orbsanding-xarm850-tcp-bound-20261022.trajex-totg-replay.json",
        {.phase_plane_point_velocity = {.desired = 0.001},
         .phase_plane_point_acceleration_departure = {.desired = 0.001},
         .phase_plane_point_acceleration_arrival = {.desired = 0.001, .required = {{.percent = 66.7, .violations = 3}}},
         .phase_plane_step_position_consistency = {.desired = 0.001},
         .phase_plane_step_velocity_consistency = {.desired = 0.001},
         .joint_sample_acceleration = {.desired = k_default_validation_tolerance_percent, .required = {{.percent = 5.07, .violations = 8}}},
         .joint_sample_finite_difference_acceleration = {.desired = k_default_validation_tolerance_percent,
                                                         .required = {{.percent = 3.95, .violations = 8}}},
         .joint_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                              .required = {{.percent = 5.93, .violations = 3}}},
         .tcp_sample_speed = {.desired = k_default_validation_tolerance_percent, .required = {{.percent = 0.201, .violations = 5}}}});
}

BOOST_AUTO_TEST_CASE(failed_trajectory_2f698337_eae1c945_trajectory_generation) {
    // TODO(RSDK-13890): Remove these required tolerances.
    generate_trajectory_from_replay_file(
        "njsanding-viam_capture_tag=2f698337-4b93-4e05-a81a-9e0906e5340c_eae1c945-b52b-4043-90c8-ca8234255b51_arm.trajex-totg-replay.json",
        {.phase_plane_point_velocity = {.desired = k_default_validation_tolerance_percent,
                                        .required = {{.percent = 14.8, .violations = 5}}},
         .phase_plane_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                      .required = {{.percent = 214, .violations = 42}}},
         .phase_plane_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                                    .required = {{.percent = 481, .violations = 1698}}},
         .joint_sample_acceleration = {.desired = k_default_validation_tolerance_percent,
                                       .required = {{.percent = 61.9, .violations = 2475}}},
         .joint_sample_finite_difference_acceleration = {.desired = k_default_validation_tolerance_percent,
                                                         .required = {{.percent = 47.1, .violations = 2346}}},
         .joint_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                .required = {{.percent = 15.2, .violations = 23}}},
         .joint_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                              .required = {{.percent = 68.1, .violations = 1470}}}});
}

BOOST_AUTO_TEST_CASE(failed_trajectory_79603105_19c5a723_trajectory_generation) {
    // TODO(RSDK-13890): Remove these required tolerances.
    generate_trajectory_from_replay_file(
        "njsanding-viam_capture_tag=79603105-8826-492c-a189-2d754aa2739c_19c5a723-909a-45c8-afd4-46f025edff81_arm.trajex-totg-replay.json",
        {.phase_plane_point_velocity = {.desired = k_default_validation_tolerance_percent,
                                        .required = {{.percent = 22.1, .violations = 10}}},
         .phase_plane_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                      .required = {{.percent = 213, .violations = 62}}},
         .phase_plane_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                                    .required = {{.percent = 589, .violations = 3019}}},
         .joint_sample_acceleration = {.desired = k_default_validation_tolerance_percent,
                                       .required = {{.percent = 59.8, .violations = 3886}}},
         .joint_sample_finite_difference_acceleration = {.desired = k_default_validation_tolerance_percent,
                                                         .required = {{.percent = 52.7, .violations = 3661}}},
         .joint_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                .required = {{.percent = 15.2, .violations = 39}}},
         .joint_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                              .required = {{.percent = 82.6, .violations = 2756}}}});
}

BOOST_AUTO_TEST_CASE(failed_trajectory_9a116016_5a3bd423_trajectory_generation) {
    // TODO(RSDK-13890): Remove these required tolerances.
    generate_trajectory_from_replay_file(
        "njsanding-viam_capture_tag=9a116016-eef3-4042-84c8-807d7b14f7e6_5a3bd423-ea97-425b-91b3-b866e93859de_arm.trajex-totg-replay.json",
        {.phase_plane_point_velocity = {.desired = k_default_validation_tolerance_percent,
                                        .required = {{.percent = 9.3, .violations = 15}}},
         .phase_plane_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                      .required = {{.percent = 203, .violations = 55}}},
         .phase_plane_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                                    .required = {{.percent = 530, .violations = 21284}}},
         .joint_sample_acceleration = {.desired = k_default_validation_tolerance_percent,
                                       .required = {{.percent = 50.9, .violations = 28601}}},
         .joint_sample_finite_difference_acceleration = {.desired = k_default_validation_tolerance_percent,
                                                         .required = {{.percent = 49, .violations = 28345}}},
         .joint_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                .required = {{.percent = 5.68, .violations = 35}}},
         .joint_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                              .required = {{.percent = 77.9, .violations = 21895}}}});
}

BOOST_AUTO_TEST_CASE(failed_trajectory_9a116016_85719301_trajectory_generation) {
    // TODO(RSDK-13890): Remove these required tolerances.
    generate_trajectory_from_replay_file(
        "njsanding-viam_capture_tag=9a116016-eef3-4042-84c8-807d7b14f7e6_85719301-2690-4824-8cf7-b436353c5034_arm.trajex-totg-replay.json",
        {.phase_plane_point_velocity = {.desired = k_default_validation_tolerance_percent,
                                        .required = {{.percent = 6.42, .violations = 14}}},
         .phase_plane_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                      .required = {{.percent = 203, .violations = 49}}},
         .phase_plane_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                                    .required = {{.percent = 531, .violations = 20665}}},
         .joint_sample_acceleration = {.desired = k_default_validation_tolerance_percent,
                                       .required = {{.percent = 55.3, .violations = 27676}}},
         .joint_sample_finite_difference_acceleration = {.desired = k_default_validation_tolerance_percent,
                                                         .required = {{.percent = 45.1, .violations = 27510}}},
         .joint_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                .required = {{.percent = 5.07, .violations = 29}}},
         .joint_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                              .required = {{.percent = 77.9, .violations = 21273}}}});
}

BOOST_AUTO_TEST_CASE(orbsanding_1209a844_trajectory_generation) {
    // TODO(RSDK-13890): Remove these required tolerances.
    generate_trajectory_from_replay_file(
        "orbsanding-1209a844d5354757b74d7917d70e138c_plan007_step002_work.trajex-totg-replay.json",
        {.phase_plane_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                      .required = {{.percent = 17, .violations = 2}}},
         .phase_plane_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                                    .required = {{.percent = 83.2, .violations = 32}}},
         .joint_sample_acceleration = {.desired = k_default_validation_tolerance_percent, .required = {{.percent = 17, .violations = 74}}},
         .joint_sample_finite_difference_acceleration = {.desired = k_default_validation_tolerance_percent,
                                                         .required = {{.percent = 17, .violations = 73}}},
         .joint_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                .required = {{.percent = 17, .violations = 2}}},
         .joint_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                              .required = {{.percent = 17, .violations = 30}}}});
}

BOOST_AUTO_TEST_CASE(orbsanding_8d1e0c32_trajectory_generation) {
    // TODO(RSDK-13890): Remove these required tolerances.
    generate_trajectory_from_replay_file(
        "orbsanding-8d1e0c325e7c4c9a8096655fdeedef99_plan002_step002_work.trajex-totg-replay.json",
        {.phase_plane_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                      .required = {{.percent = 1.54, .violations = 5}}},
         .phase_plane_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                                    .required = {{.percent = 235, .violations = 106}}},
         .joint_sample_acceleration = {.desired = k_default_validation_tolerance_percent,
                                       .required = {{.percent = 21.5, .violations = 221}}},
         .joint_sample_finite_difference_acceleration = {.desired = k_default_validation_tolerance_percent,
                                                         .required = {{.percent = 31.6, .violations = 226}}},
         .joint_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                .required = {{.percent = 0.308, .violations = 1}}},
         .joint_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                              .required = {{.percent = 41.7, .violations = 103}}},
         .tcp_sample_speed = {.desired = k_default_validation_tolerance_percent, .required = {{.percent = 0.269, .violations = 20}}}});
}

BOOST_AUTO_TEST_CASE(orbsanding_b3d06c98_plan001_trajectory_generation) {
    // TODO(RSDK-13890): Remove these required tolerances.
    generate_trajectory_from_replay_file(
        "orbsanding-b3d06c9801b741578b9a9b3b1acf4545_plan001_step002_work.trajex-totg-replay.json",
        {.phase_plane_point_velocity = {.desired = k_default_validation_tolerance_percent,
                                        .required = {{.percent = 5.46, .violations = 1}}},
         .phase_plane_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                      .required = {{.percent = 0.273, .violations = 2}}},
         .phase_plane_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                                    .required = {{.percent = 83, .violations = 26}}},
         .joint_sample_acceleration = {.desired = k_default_validation_tolerance_percent,
                                       .required = {{.percent = 14.7, .violations = 58}}},
         .joint_sample_finite_difference_acceleration = {.desired = k_default_validation_tolerance_percent,
                                                         .required = {{.percent = 11.5, .violations = 63}}},
         .joint_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                              .required = {{.percent = 17.7, .violations = 26}}},
         .tcp_sample_speed = {.desired = k_default_validation_tolerance_percent, .required = {{.percent = 0.189, .violations = 11}}}});
}

BOOST_AUTO_TEST_CASE(orbsanding_b3d06c98_plan005_trajectory_generation) {
    // TODO(RSDK-13890): Remove these required tolerances.
    generate_trajectory_from_replay_file(
        "orbsanding-b3d06c9801b741578b9a9b3b1acf4545_plan005_step002_work.trajex-totg-replay.json",
        {.phase_plane_point_velocity = {.desired = k_default_validation_tolerance_percent,
                                        .required = {{.percent = 5.44, .violations = 1}}},
         .phase_plane_point_acceleration_departure = {.desired = k_default_validation_tolerance_percent,
                                                      .required = {{.percent = 0.272, .violations = 2}}},
         .phase_plane_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                                    .required = {{.percent = 83, .violations = 26}}},
         .joint_sample_acceleration = {.desired = k_default_validation_tolerance_percent,
                                       .required = {{.percent = 12.4, .violations = 65}}},
         .joint_sample_finite_difference_acceleration = {.desired = k_default_validation_tolerance_percent,
                                                         .required = {{.percent = 9.32, .violations = 63}}},
         .joint_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                              .required = {{.percent = 17.6, .violations = 26}}},
         .tcp_sample_speed = {.desired = k_default_validation_tolerance_percent, .required = {{.percent = 0.191, .violations = 9}}}});
}

BOOST_AUTO_TEST_CASE(RSDK_14509_orbsanding_13b848ed_run1_trajectory_generation, *boost::unit_test::disabled()) {
    generate_trajectory_from_replay_file("orbsanding-13b848ed78d24c6c93d36dc30171b040_run1_plan001_step002_work.trajex-totg-replay.json");
}

BOOST_AUTO_TEST_CASE(RSDK_14509_orbsanding_13b848ed_run2_trajectory_generation, *boost::unit_test::disabled()) {
    generate_trajectory_from_replay_file("orbsanding-13b848ed78d24c6c93d36dc30171b040_run2_plan001_step002_work.trajex-totg-replay.json");
}

// This is the regression test for RSDK-14911. A GP8 sanding move's 82 waypoints give 22 corners
// turning by less than acos can resolve, each blended with an arc at the min_blend_curvature radius
// cap. Every arc must lie on the path; the kinematics validator's comparison of each sample's
// position against its velocity is what catches one that doesn't.
//
// The driver wrote no replay record, since generation produced a trajectory. This one was rebuilt
// from the move's realtime capture: the waypoints and limits as captured, and the driver's default
// path options, which match the options in its replay records from the same machine. Built this way,
// the trajectory's second 3 Hz sample reproduces the position the driver streamed to four decimals.
//
// Both validators run at their default tolerance.
BOOST_AUTO_TEST_CASE(RSDK_14911_gp8_blend_arc_displaced_from_path) {
    // TODO(RSDK-13890): Remove these required tolerances.
    generate_trajectory_from_replay_file("gp8_blend_arc_displaced_from_path-20261110.trajex-totg-replay.json",
                                         {.phase_plane_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                                                                     .required = {{.percent = 0.134, .violations = 1}}}});
}

// A forward step reaching the exit of a 5.3 mm arc is re-ended on the boundary, where its limits are
// read from the straight that follows. That straight has no acceleration limit, so the landing at
// s_dot 0.1584 is accepted, though it is above the arc's limit curve at its exit (0.15586). No limit
// hit is raised, and the arc's exit is never considered as a switching point. The backward pass from
// the end of the path then reaches the exit above the same curve, and generation fails with
// infeasible acceleration bounds.
//
// TODO(RSDK-13890): Enable once breach detection at a boundary checks the segment being left. The
// arc's exit must then be decided as a step-up switching point, which is RSDK-12850's search.
BOOST_AUTO_TEST_CASE(RSDK_13890_arc_exit_breach_undetected_0fb4d71c, *boost::unit_test::disabled()) {
    generate_trajectory_from_replay_file(
        "viam_capture_tag=0fb4d71c-11ba-4e7d-a78d-f0b86b5c6fe4_f15ea21f-d8cf-434e-ada5-bedc1095fbe0_arm.trajex-totg-replay.json");
}

// The breach above, at a boundary between two arcs rather than an arc and a straight. A forward step
// reaching the exit of a 1.7e-2 arc is re-ended on the boundary at s_dot 0.25492, above that arc's
// limit curve at its exit (0.25207), and is checked against the arc that follows, whose curve there
// is 0.26755. The backward pass from an extremum just past the boundary then reaches it above the
// first arc's curve, and generation fails with infeasible acceleration bounds.
//
// TODO(RSDK-13890): Enable with 0fb4d71c. Here the curve is finite on both sides of the boundary.
BOOST_AUTO_TEST_CASE(failed_trajectory_281279c7_95c23110_trajectory_generation, *boost::unit_test::disabled()) {
    generate_trajectory_from_replay_file(
        "njsanding-viam_capture_tag=281279c7-c5b2-4886-b133-3df6b6c1fea1_95c23110-2927-4e8b-ac51-d8da42e36ff6_arm.trajex-totg-replay.json");
}

// Two arcs meet at s 31.8725 with continuous tangents, and the second is 23 times as curved as the
// first (1689 against 74.4), so the acceleration limit curve falls by a factor of 4.8 across the
// boundary. The switching point search returns a nondifferentiable extremum of the first arc's curve
// 5.8e-7 short of the boundary, at s_dot 0.23511. Forward integration from it is re-ended on the
// boundary at the same s_dot and hits the second arc's curve there, at 0.04904. The next switching
// point is the one it started from, and generation fails because forward integration made no progress.
//
// TODO(RSDK-13890,RSDK-12850): Enable once a switching point near a boundary is judged against the curve on the
// far side of it as well. This is the switching point search reaching the boundary blind spot that
// 0fb4d71c and RSDK-14913 reach through breach detection and the Eq. 40 escape search.
BOOST_AUTO_TEST_CASE(RSDK_13890_extremum_short_of_arc_boundary_c77c8e8e, *boost::unit_test::disabled()) {
    generate_trajectory_from_replay_file(
        "viam_capture_tag=c77c8e8e-d3be-4a3c-9934-88dbd0d20cfc_55ec861e-803c-4c79-bc0f-fdd10f7d1748_arm.trajex-totg-replay.json");
}

// A 179.8 degree stroke reversal is blended by an arc of radius 1.4e-5, just under the curvature cap,
// and the acceleration limit curve across it is about 0.0093. Forward integration hits that curve
// inside the arc, and the velocity switching point search returns an escape exactly on the arc's exit,
// on the velocity curve at s_dot 2.5707. Judged from the straight that follows, which has no
// acceleration limit, that point is not above the acceleration curve, so it is accepted. The backward
// pass from it steps into the arc at about 275 times the arc's curve, and generation fails with
// infeasible acceleration bounds.
//
// TODO(RSDK-12850): Enable once a switching point on a boundary is judged against the segment the
// trajectory arrives from.
BOOST_AUTO_TEST_CASE(RSDK_14913_gp8_reversal_blend_velocity_escape, *boost::unit_test::disabled()) {
    generate_trajectory_from_replay_file("gp8_reversal_blend_velocity_escape-20261110.trajex-totg-replay.json");
}

// Forward integration rides the velocity limit curve at s_dot 2.86 until s 42.0637, where the curve falls
// faster than braking can follow. The switching point search returns a velocity escape at s 42.2717 and
// s_dot 2.69316, where the braking trajectory is tangent to the curve. The first backward step from it,
// solved for the acceleration where it lands alone, lands 1.5e-6 above the curve (2.6934928 against
// 2.6934913), and generation fails because backward integration exceeded the limit curve. The switching
// point is right and the step is not: solved to be feasible at both of its ends, the same step lands
// 7.4e-6 under the curve.
//
// TODO(RSDK-15074): Enable once backward steps are solved to be feasible at both ends.
BOOST_AUTO_TEST_CASE(RSDK_15074_backward_step_over_curve_at_velocity_escape_72edfc6f, *boost::unit_test::disabled()) {
    generate_trajectory_from_replay_file(
        "njsanding-viam_capture_tag=72edfc6f-e5c1-4698-824f-01aad41c9e2f_94d586de-f78f-40d1-9c5f-2df5dc0df264_arm.trajex-totg-replay.json");
}

BOOST_AUTO_TEST_SUITE_END()  // replay_regression_tests
