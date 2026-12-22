#include <algorithm>
#include <cmath>
#include <memory>
#include <numbers>
#include <variant>
#include <vector>

#include <boost/test/unit_test.hpp>

#include <viam/trajex/totg/observers.hpp>
#include <viam/trajex/totg/path.hpp>
#include <viam/trajex/totg/test/test_utils.hpp>
#include <viam/trajex/totg/trajectory.hpp>
#include <viam/trajex/types/arc_length.hpp>
#include <viam/trajex/types/xt.hpp>

#if __has_include(<xtensor/misc/xmanipulation.hpp>)
#include <xtensor/misc/xmanipulation.hpp>
#else
#include <xtensor/xmanipulation.hpp>
#endif

namespace {

using namespace viam::trajex::totg;
using namespace viam::trajex::totg::test;
using viam::trajex::arc_length;
using viam::trajex::arc_velocity;
using viam::trajex::xmatrix;
using viam::trajex::xvector;
using kind = trajectory::switching_point_kind;

// Every walk here turns two right-angle corners, and this deviation is large enough that each blend takes half
// of the middle leg, so the two arcs meet with no line between them. That join is what these tests are about.
void configure_arc_join(trajectory_test_fixture& fixture,
                        const xmatrix<>& waypoints,
                        const xvector<>& max_velocity,
                        const xvector<>& max_acceleration) {
    fixture.set_waypoints_rad(waypoints).set_max_velocity(max_velocity).set_max_acceleration(max_acceleration).set_max_blend_deviation(0.5);
}

// Checks that the join is a nondifferentiable extremum switching point, exactly where the arcs meet.
void check_extremum_switching_point_at_join(const trajectory& traj, const trajectory_integration_event_collector& collector) {
    BOOST_REQUIRE_EQUAL(path_type_sequence(traj.path()), "LCCL");
    const auto join = (*std::next(traj.path().begin(), 2)).start();

    std::vector<arc_length> extrema;
    for (const auto& ev : collector.events()) {
        if (const auto* backward = std::get_if<trajectory::integration_observer::started_backward_event>(&ev)) {
            if (backward->kind == kind::k_nondifferentiable_extremum) {
                extrema.push_back(backward->start.s);
            }
        }
    }
    BOOST_CHECK_EQUAL(std::ranges::count(extrema, join), 1);
}

// Along (0,0,0) -> (0,0,2) -> (1,1,2) -> (2,0,2) the middle leg is diagonal in x and y. The first arc turns from
// z onto it and curves only in z, so z is extremal at its end. The second turns from it within the xy-plane, so
// every joint it moves has some velocity at its start and none is extremal there. With x slower than y, the
// second arc's limit curve rises away from the join while the first's falls into it, so the join is a minimum,
// and z's limit is chosen so the curve is continuous across it.
const xmatrix<> k_diagonal_walk = {{0.0, 0.0, 0.0}, {0.0, 0.0, 2.0}, {1.0, 1.0, 2.0}, {2.0, 0.0, 2.0}};
const xvector<> k_diagonal_acceleration = {1.0, 2.0, 3.0 / std::sqrt(2.0)};
const xvector<> k_diagonal_velocity = {10.0, 10.0, 10.0};

}  // namespace

BOOST_AUTO_TEST_SUITE(acceleration_switching_point_search)

// Three edges of a cube. Both arcs have radius 1/2 and curve by the same amount, x on the first and z on the
// second, so the limit curve is continuous across the join, and x is extremal at the first arc's end while z is
// extremal at the second's start. The join is a switching point, found from either side: the search finds it
// through the segment after the first arc, or through the segment before the second. Only if both neighbour
// lookups fail is it missed, and then generation fails.
//
// Every switching point sits where one joint carries the whole curvature, 2 s_dot^2 = 1, so at s_dot = 1/sqrt(2).
//
// TODO(RSDK-13890): Remove these required tolerances. Joint y is extremal where the first arc leaves the line,
// so the acceleration departing onto the arc should be zero, but the mandate is taken epsilon inside the arc
// and the trajectory leaves accelerating.
BOOST_AUTO_TEST_CASE(cube_walk_finds_extremum_where_two_arcs_meet) {
    constexpr double k_arc = std::numbers::pi / 4.0;
    constexpr double k_on_curve = std::numbers::sqrt2 / 2.0;

    trajectory_test_fixture fixture(3);
    fixture.validation = {
        .phase_plane_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                                   .required = {{.percent = 101.0, .violations = 296}}},
        .joint_sample_acceleration = {.desired = k_default_validation_tolerance_percent, .required = {{.percent = 0.209, .violations = 1}}},
        .joint_sample_finite_difference_acceleration = {.desired = k_default_validation_tolerance_percent,
                                                        .required = {{.percent = 0.125, .violations = 2}}},
        .joint_point_acceleration_arrival = {.desired = k_default_validation_tolerance_percent,
                                             .required = {{.percent = 0.284, .violations = 2}}},
    };
    configure_arc_join(fixture,
                       xmatrix<>{{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {1.0, 1.0, 0.0}, {1.0, 1.0, 1.0}},
                       xvector<>{1.0, 1.0, 1.0},
                       xvector<>{1.0, 1.0, 1.0});

    fixture.expectation_observer_->expect_forward_start(arc_length{0.0}, arc_velocity{0.0})
        .expect_hit_limit(arc_length{0.5}, arc_velocity{1.0}, arc_velocity{k_on_curve}, arc_velocity{1.0})
        .expect_backward_start(arc_length{0.5}, arc_velocity{k_on_curve}, kind::k_discontinuous_curvature)
        .expect_splice(trajectory::seconds{1.02494}, size_t{134})
        .expect_forward_start(arc_length{0.5}, arc_velocity{k_on_curve})
        .expect_hit_limit(arc_length{1.03766}, arc_velocity{0.823164}, arc_velocity{0.823164}, arc_velocity{1.13670})
        .expect_backward_start(arc_length{0.5 + k_arc}, arc_velocity{k_on_curve}, kind::k_nondifferentiable_extremum)
        .expect_splice(trajectory::seconds{2.10734}, size_t{184})
        .expect_forward_start(arc_length{0.5 + k_arc}, arc_velocity{k_on_curve})
        .expect_hit_limit(arc_length{1.82305}, arc_velocity{0.823164}, arc_velocity{0.823164}, arc_velocity{1.13670})
        .expect_backward_start(arc_length{0.5 + (2.0 * k_arc)}, arc_velocity{k_on_curve}, kind::k_discontinuous_curvature)
        .expect_splice(trajectory::seconds{3.18973}, size_t{184})
        .expect_forward_start(arc_length{0.5 + (2.0 * k_arc)}, arc_velocity{k_on_curve})
        .expect_backward_start(arc_length{1.0 + (2.0 * k_arc)}, arc_velocity{0.0}, kind::k_path_end)
        .expect_splice(trajectory::seconds{4.21467}, size_t{385});

    const trajectory traj = fixture.create_and_validate();
}

// The extremum is at the first arc's end only, so the join is found through the segment after it alone.
//
// TODO(RSDK-13890): Fails today. Joints x and y are extremal where the first arc leaves the line, and eq. 38
// Case B decides that boundary from s_ddot_max sampled epsilon inside the arc, which says it is not a switching
// point. At an extremal boundary the acceleration departing onto the arc is zero, which says it is. Missing it,
// backward integration from the join runs into the limit curve.
BOOST_AUTO_TEST_CASE(RSDK_13890_diagonal_walk_finds_extremum_ending_the_first_arc, *boost::unit_test::disabled()) {
    trajectory_test_fixture fixture(3);
    configure_arc_join(fixture, k_diagonal_walk, k_diagonal_velocity, k_diagonal_acceleration);
    fixture.allow_any_events().enable_event_collection();
    const trajectory traj = fixture.create_and_validate();
    check_extremum_switching_point_at_join(traj, *fixture.collector_);
}

// The same walk backward puts the extremum at the second arc's start only, so the join is found through the
// segment before it alone.
//
// TODO(RSDK-12850): Fails today. The path reports z's extremum one ULP before the second arc's start, and the
// search drops roots behind its cursor. A root just past an arc's end is snapped to it, but there is no such
// allowance at an arc's start. Missing it, backward integration from the arc's end runs into the limit curve.
BOOST_AUTO_TEST_CASE(RSDK_12850_reversed_diagonal_walk_finds_extremum_starting_the_second_arc, *boost::unit_test::disabled()) {
    trajectory_test_fixture fixture(3);
    const xmatrix<> reversed = xt::flip(k_diagonal_walk, 0);
    configure_arc_join(fixture, reversed, k_diagonal_velocity, k_diagonal_acceleration);
    fixture.allow_any_events().enable_event_collection();
    const trajectory traj = fixture.create_and_validate();
    check_extremum_switching_point_at_join(traj, *fixture.collector_);
}

BOOST_AUTO_TEST_SUITE_END()  // acceleration_switching_point_search
