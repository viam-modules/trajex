// Test utility functions shared across multiple test files
#pragma once

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <viam/trajex/totg/observers.hpp>
#include <viam/trajex/totg/path.hpp>
#include <viam/trajex/totg/trajectory.hpp>
#include <viam/trajex/totg/waypoint_accumulator.hpp>
#include <viam/trajex/types/arc_length.hpp>
#include <viam/trajex/types/xt.hpp>

namespace viam::trajex::totg::test {

/// Check if two configurations are close within tolerance
bool configs_close(const xvector<>& a, const xvector<>& b, double tolerance = 1e-6);

/// Verify path visits all waypoints within max_deviation
void verify_path_visits_waypoints(const path& p, const xmatrix<>& waypoints, double max_deviation);

/// Build a segment-type string: 'L' per linear segment, 'C' per circular, left to right.
/// Example: a 3-waypoint path with a single circular blend yields "LCL".
std::string path_type_sequence(const path& p);

/// Returns the angle between two nonzero vectors, in [0, pi], accurate everywhere including near 0 and pi.
double angle_between(const xvector<>& a, const xvector<>& b);

/// Returns how far an arc's curvature may sit from the one path construction chose for it, as a
/// fraction of that value.
double curvature_refit_bound(const path::segment::view& arc);

/// Validates the geometry of a path against the waypoints and options it was built from.
///
/// The segments and their joins are checked directly rather than by sampling the path, since an arc
/// can be far shorter than any sampling interval and a sample would never land on it. Every
/// bound is derived from the error bounds path declares and from the rounding of this function's own
/// arithmetic, so a failure means the path broke its contract rather than that a tolerance was tight.
void validate_path_quality(const path& p, const waypoint_accumulator& waypoints, const path::options& opts);

/// The quaternion w, x, y, z for a URDF fixed-axis XYZ rpy, which composes as
/// Rz(yaw) * Ry(pitch) * Rx(roll).
std::array<double, 4> rpy_to_quaternion(double roll, double pitch, double yaw);

/// The Yaskawa GP12: six revolute joints and a fixed tool, transcribed from gp12.urdf. The tool's
/// origin keeps that file's truncated rpy rather than exact multiples of pi, as the model table it
/// replaced did, so the regression tests that use it still run the arm they were written against.
kinematics::chain gp12_chain();

/// 3xN linear-velocity Jacobian of a planar 2-link arm at joint angles q=[q1,q2].
/// Rows are [dx; dy; dz]; dz is always 0 (planar). Lengths l1,l2 in metres.
xmatrix<> planar_2link_jacobian(double l1, double l2, const xvector<>& q);

/// The TCP's linear speed per unit of arc velocity for the planar 2-link, and its derivative along
/// the path, for tests that build tcp_limits by hand. The derivative is a central difference of
/// ||planar_2link_jacobian(q) * q_prime|| along the path. Empty where that speed is exactly zero,
/// as the evaluator contract asks, since the derivative does not exist there.
std::optional<trajectory::tcp_limits::linear_speed_per_arc_velocity> planar_2link_linear_speed_per_arc_velocity(
    double l1, double l2, const xvector<>& q, const xvector<>& q_prime, const xvector<>& q_double_prime);

/// Builds tcp_limits for a planar 2-link (l1 = l2 = 1).
trajectory::tcp_limits planar_2link_tcp_limits(double max_linear_speed);

/// Maximum realized Cartesian TCP speed over a finished trajectory, for a planar 2-link arm.
/// At each sampled instant the realized TCP velocity is J(q)*q_dot; this returns the peak of
/// its Euclidean norm. Used to verify a TCP-limited trajectory respects its v_TCP cap.
double max_realized_tcp_speed(const trajectory& traj, double l1, double l2, int samples = 1000);

/// Observer that validates expectations as events occur.
class expectation_observer final : public trajectory::integration_observer {
   public:
    struct expected_forward_start {
        std::optional<arc_length> s;
        std::optional<arc_velocity> s_dot;
        std::optional<double> tolerance_percent;
    };

    struct expected_hit_limit {
        std::optional<arc_length> s;
        std::optional<arc_velocity> s_dot;
        std::optional<arc_velocity> s_dot_max_acc;
        std::optional<arc_velocity> s_dot_max_vel;
        std::optional<double> tolerance_percent;
    };

    struct expected_backward_start {
        std::optional<arc_length> s;
        std::optional<arc_velocity> s_dot;
        std::optional<trajectory::switching_point_kind> kind;
        std::optional<double> tolerance_percent;
    };

    struct expected_splice {
        std::optional<trajectory::seconds> duration;
        std::optional<std::size_t> num_pruned;
        std::optional<double> tolerance_percent;
    };

    using integration_expectation = std::variant<expected_forward_start, expected_hit_limit, expected_backward_start, expected_splice>;

    explicit expectation_observer(double default_tolerance_percent = 0.1);

    expectation_observer& expect_forward_start(std::optional<arc_length> s = std::nullopt,
                                               std::optional<arc_velocity> s_dot = std::nullopt,
                                               std::optional<double> tolerance_percent = std::nullopt);

    expectation_observer& expect_hit_limit(std::optional<arc_length> s = std::nullopt,
                                           std::optional<arc_velocity> s_dot = std::nullopt,
                                           std::optional<arc_velocity> acc_limit = std::nullopt,
                                           std::optional<arc_velocity> vel_limit = std::nullopt,
                                           std::optional<double> tolerance_percent = std::nullopt);

    expectation_observer& expect_backward_start(std::optional<arc_length> s = std::nullopt,
                                                std::optional<arc_velocity> s_dot = std::nullopt,
                                                std::optional<trajectory::switching_point_kind> kind = std::nullopt,
                                                std::optional<double> tolerance_percent = std::nullopt);

    expectation_observer& expect_splice(std::optional<trajectory::seconds> duration = std::nullopt,
                                        std::optional<std::size_t> num_pruned = std::nullopt,
                                        std::optional<double> tolerance_percent = std::nullopt);

    void verify_all_expectations_met() const;

    const std::deque<integration_expectation>& get_expectations() const;

    double get_default_tolerance_percent() const;

    void on_started_forward_integration(const trajectory&, started_forward_event event) override;

    void on_hit_limit_curve(const trajectory&, limit_hit_event event) override;

    void on_started_backward_integration(const trajectory&, started_backward_event event) override;

    void on_trajectory_extended(const trajectory& traj, splice_event event) override;

    void on_failed(std::exception_ptr, std::shared_ptr<const trajectory>) noexcept override;

   private:
    double default_tolerance_percent_;
    std::deque<integration_expectation> expectations_;
};

// Checks and criteria. A check is one comparison a validator makes, at one place. A criterion accumulates
// every check of one category over a trajectory and keeps what verifying it needs: how many checks were
// violations, the first violation, and the worst check of all, violation or not.

// What a check compares. Each comparison has one form, taken from the predicate the validators applied
// before measuring, and knows the smallest tolerance, in percent, at which it passes.

// Each comparison's tolerance_needed() is the smallest tolerance, in percent, at which it passes: zero when it
// passes with no tolerance, and +inf when no finite tolerance passes it, which includes any excess over zero
// and any NaN.

/// `value <= limit * (1 + tolerance / 100)`. The phase-plane velocity check and every joint limit check.
struct limit_comparison {
    double value;
    double limit;

    double tolerance_needed() const;

    friend std::ostream& operator<<(std::ostream& os, const limit_comparison& comparison);
};

/// `value` within `[lower, upper]`, widened on both sides by `max(|lower|, |upper|) * tolerance / 100`. The
/// phase-plane acceleration check.
struct band_comparison {
    double value;
    double lower;
    double upper;

    double tolerance_needed() const;

    friend std::ostream& operator<<(std::ostream& os, const band_comparison& comparison);
};

/// `BOOST_CHECK_CLOSE(a, b, tolerance)`, whose strong form takes the larger of the two relative differences.
/// The kinematic consistency checks.
struct close_comparison {
    double a;
    double b;

    double tolerance_needed() const;

    friend std::ostream& operator<<(std::ostream& os, const close_comparison& comparison);
};

// Exact comparisons either hold or do not, so they need zero tolerance or no finite tolerance at all.

/// `Order{}(lhs, rhs)`, where `Order` is a standard comparison object such as `std::less<>` or
/// `std::greater_equal<>`. NaN fails every one of them.
template <std::relation<double, double> Order>
struct ordered_comparison {
    double lhs;
    double rhs;

    double tolerance_needed() const {
        return Order{}(lhs, rhs) ? 0.0 : std::numeric_limits<double>::infinity();
    }

    static constexpr std::string_view symbol() noexcept {
        if constexpr (std::same_as<Order, std::less<>>) {
            return "<";
        } else if constexpr (std::same_as<Order, std::less_equal<>>) {
            return "<=";
        } else if constexpr (std::same_as<Order, std::greater<>>) {
            return ">";
        } else if constexpr (std::same_as<Order, std::greater_equal<>>) {
            return ">=";
        } else {
            static_assert(sizeof(Order) == 0, "no symbol for this order");
        }
    }

    friend std::ostream& operator<<(std::ostream& os, const ordered_comparison& comparison) {
        return os << comparison.lhs << ' ' << symbol() << ' ' << comparison.rhs;
    }
};

/// `std::isfinite(value)`. Ordering alone admits infinity, since `inf >= 0` holds.
struct finite_comparison {
    double value;

    double tolerance_needed() const;

    friend std::ostream& operator<<(std::ostream& os, const finite_comparison& comparison);
};

// Where a check happens.

/// An integration point.
struct at_point {
    std::size_t index;
    arc_length s;

    friend std::ostream& operator<<(std::ostream& os, const at_point& where);
};

/// The step from integration point `from` to the next.
struct across_step {
    std::size_t from;
    arc_length s_from;
    arc_length s_to;

    friend std::ostream& operator<<(std::ostream& os, const across_step& where);
};

/// One joint at an integration point, on one side of it. A point exactly on a segment boundary has two sides,
/// since the path's second derivative jumps there: it departs on the outgoing segment and arrives on the
/// incoming one.
struct at_point_joint {
    enum side {
        k_departure,
        k_arrival,
    };

    std::size_t index;
    arc_length s;
    std::size_t joint;
    enum side side;

    friend std::ostream& operator<<(std::ostream& os, const at_point_joint& where);
};

/// One joint at one sample.
struct at_sample_joint {
    trajectory::seconds t;
    std::size_t joint;

    friend std::ostream& operator<<(std::ostream& os, const at_sample_joint& where);
};

/// One joint across two consecutive samples.
struct across_samples_joint {
    trajectory::seconds t_from;
    trajectory::seconds t_to;
    std::size_t joint;

    friend std::ostream& operator<<(std::ostream& os, const across_samples_joint& where);
};

/// One comparison at one place.
template <typename Where, typename Comparison>
struct check {
    Where where;
    Comparison comparison;

    friend std::ostream& operator<<(std::ostream& os, const check& c) {
        os << c.where << ": " << c.comparison;
        // An exact check needs either no tolerance or no finite one, and saying so adds nothing.
        if (const auto needed = c.comparison.tolerance_needed(); needed > 0.0 && std::isfinite(needed)) {
            os << " (needs " << needed << "%)";
        }
        return os;
    }
};

/// The tolerances, in percent, a criterion is held to. Desired is what the code should meet. Required, when
/// present, is what a test needs until it can, together with how many checks are expected to exceed desired
/// in the meantime.
struct tolerances {
    struct required {
        double percent;
        std::size_t violations;
    };

    /// Tolerances nothing can exceed, since no check needs more than infinite tolerance, so the criterion
    /// always passes.
    static tolerances disabled() noexcept {
        return {.desired = std::numeric_limits<double>::infinity()};
    }

    double desired = 0.0;
    std::optional<struct required> required = std::nullopt;
};

/// The decision about measurements held to tolerances: what judging found wrong, if anything, and the required
/// tolerance that would mitigate it. A verdict is true when nothing is wrong. Judging is pure, so its rules can
/// be tested directly; reporting a verdict as a test failure is a separate step.
struct verdict {
    enum problem {
        k_required_not_above_desired,
        k_beyond_desired,
        k_beyond_required,
        k_required_no_longer_needed,
        k_required_too_loose,
        k_more_violations_than_expected,
        k_far_fewer_violations_than_expected,
        k_inconsistent_measurement,
    };

    /// How far a required tolerance may sit above the tolerance actually needed. Let `needed` be the
    /// tolerance, in percent, that the criterion's worst check needs: its tolerance_needed(). A criterion with
    /// a required tolerance R passes only while `needed <= R <= k_window * needed`. Both ends are tolerances;
    /// the constant scales the needed tolerance. Above the window, `needed` is beyond R; below it, R is too
    /// loose and would hide an improvement. Expected violation counts get the same window, plus two.
    ///
    /// So the window is relative to `needed`, not a band in percentage points. A mitigation sits at its
    /// geometric middle (see mitigation_for), which at 1.5 lets `needed` drift by about 22% up or 18% down
    /// before the criterion fails again. With `needed` at 5%, R may be anywhere from 5% to 7.5%, the
    /// mitigation is an R of 6.1%, and it stays quiet while `needed` is between about 4.07% and 6.1%. With
    /// `needed` at 213%, the same mitigation stays quiet from roughly 173% to 260%.
    ///
    /// The value trades noise against sensitivity. Smaller, and the drift between unrelated commits, build
    /// configurations and platforms fires the ratchet for nothing; larger, and real regressions and
    /// improvements pass unnoticed. 1.5 is provisional: it should be chosen from how much worst cases actually
    /// differ across configurations, once the converted overrides measure that.
    static constexpr double k_window = 1.5;

    /// The required tolerance at the middle of the window for these measurements, its percent rounded to two
    /// significant figures. Absent when the worst check needs no finite tolerance.
    static std::optional<struct tolerances::required> mitigation_for(double worst_needed_percent, std::size_t violations);

    /// What a verdict is rendered on: the tolerance the worst check needed, absent when nothing was checked,
    /// and how many checks exceeded desired.
    struct evidence {
        std::optional<double> worst_needed_percent;
        std::size_t violations;
    };

    /// The verdict on evidence held to tolerances.
    static verdict render(const tolerances& tolerances, const evidence& evidence);

    explicit operator bool() const noexcept {
        return problems.empty();
    }

    std::vector<problem> problems;
    std::optional<struct tolerances::required> mitigation;

    friend std::ostream& operator<<(std::ostream& os, problem p);

   private:
    verdict() = default;
};

/// Every check of one category over a trajectory, under a name for failure messages. A check is a violation
/// when it needs more tolerance than the desired one.
template <typename Where, typename Comparison>
class criterion {
   public:
    using check_type = check<Where, Comparison>;

    explicit criterion(std::string name, struct tolerances tolerances = {}) : name_{std::move(name)}, tolerances_{std::move(tolerances)} {}

    const std::string& name() const noexcept {
        return name_;
    }

    const struct tolerances& tolerances() const noexcept {
        return tolerances_;
    }

    void add(const Where& where, const Comparison& comparison) {
        const auto needed = comparison.tolerance_needed();
        if (needed > tolerances_.desired) {
            ++violations_;
            if (!first_violation_) {
                first_violation_.emplace(check_type{where, comparison});
            }
        }
        if (!worst_ || needed > worst_->comparison.tolerance_needed()) {
            worst_.emplace(check_type{where, comparison});
        }
    }

    std::size_t violations() const noexcept {
        return violations_;
    }

    const std::optional<check_type>& first_violation() const noexcept {
        return first_violation_;
    }

    const std::optional<check_type>& worst() const noexcept {
        return worst_;
    }

    verdict::evidence evidence() const {
        return {.worst_needed_percent = worst_ ? std::optional<double>{worst_->comparison.tolerance_needed()} : std::nullopt,
                .violations = violations_};
    }

    verdict judge() const {
        return verdict::render(tolerances_, evidence());
    }

   private:
    std::string name_;
    struct tolerances tolerances_;
    std::size_t violations_ = 0;
    std::optional<check_type> first_violation_;
    std::optional<check_type> worst_;
};

/// The desired tolerance, in percent, the validators hold each category to unless a test says otherwise.
constexpr double k_default_validation_tolerance_percent = 0.1;

/// The tolerances of every category the validators measure in percent. A test names only the categories it
/// overrides; the rest keep the default desired tolerance. Exact checks have no member: they are never
/// relaxed.
struct validation_tolerances {
    /// The same tolerances for every category.
    static validation_tolerances uniform(const tolerances& tolerances);

    tolerances phase_plane_velocity = {.desired = k_default_validation_tolerance_percent};
    tolerances phase_plane_acceleration = {.desired = k_default_validation_tolerance_percent};
    tolerances position_consistency = {.desired = k_default_validation_tolerance_percent};
    tolerances velocity_consistency = {.desired = k_default_validation_tolerance_percent};
    tolerances joint_velocity = {.desired = k_default_validation_tolerance_percent};
    tolerances joint_acceleration = {.desired = k_default_validation_tolerance_percent};
    tolerances finite_difference_acceleration = {.desired = k_default_validation_tolerance_percent};
    tolerances point_joint_velocity = {.desired = k_default_validation_tolerance_percent};
    tolerances point_joint_acceleration_departure = {.desired = k_default_validation_tolerance_percent};
    tolerances point_joint_acceleration_arrival = {.desired = k_default_validation_tolerance_percent};
};

/// Validates fundamental trajectory invariants.
void validate_trajectory_invariants(const trajectory& traj, const validation_tolerances& tolerances = {});

/// Validates joint-space kinematic bounds across a dense sampling of the trajectory, and exactly at its
/// integration points.
///
/// Checks at integration points:
///   - Velocity and acceleration bounds, computed from the path's derivatives. Acceleration is checked
///     departing each point with its own s_ddot, and arriving at it with the previous point's s_ddot, on
///     the incoming segment where the point sits on a segment boundary. Velocity differs between the sides
///     only at a boundary, so that is the only place its arrival side is checked
///
/// Checks at samples:
///   - Boundary conditions: zero velocity at start/end, zero acceleration at end
///   - Velocity and acceleration bounds at every sample
///   - Velocity continuity via finite differences (catches instantaneous joint-velocity jumps
///     that the arc-length phase-plane check in validate_trajectory_invariants cannot detect)
///   - Position-velocity consistency: finite difference of position should match trapezoidal
///     velocity estimate; large discrepancy indicates the two fields are mutually inconsistent
void validate_joint_kinematics(const trajectory& traj,
                               const xvector<>& max_velocity,
                               const xvector<>& max_acceleration,
                               const validation_tolerances& tolerances = {});

/// Test fixture for trajectory integration tests.
struct trajectory_test_fixture {
    path::options path_opts;
    trajectory::options traj_opts;
    std::shared_ptr<expectation_observer> expectation_observer_;
    composite_integration_observer composite_observer_;
    validation_tolerances validation;
    size_t dof_;
    xmatrix<> waypoints_;

    // Trajectory-wide expectations (optional)
    struct expected_duration {
        trajectory::seconds duration;
        std::optional<double> tolerance_percent;
    };
    struct expected_path_length {
        arc_length length;
        std::optional<double> tolerance_percent;
    };

    std::optional<expected_duration> expected_duration_;
    std::optional<size_t> expected_integration_point_count_;
    std::optional<expected_path_length> expected_path_length_;

    // Legacy comparison (A/B testing against reference implementation)
    bool compare_with_legacy_ = false;
    std::optional<double> legacy_duration_;
    std::optional<double> legacy_path_length_;
    std::optional<double> legacy_generation_time_ms_;
    double legacy_path_tolerance_percent = 5.0;
    double legacy_duration_tolerance_percent = 5.0;

    // Event validation control
    bool allow_any_events_ = false;

    // Joint-space kinematic validation
    bool validate_joint_kinematics_ = true;

    // JSON output for visualization
    std::optional<std::string> json_output_filename_;
    bool json_on_failure_only_ = false;
    bool assert_on_create_failure_ = true;
    std::shared_ptr<trajectory_integration_event_collector> collector_;

    explicit trajectory_test_fixture(size_t dof = 6, double expectation_tolerance_percent = 0.1);

    trajectory_test_fixture& set_waypoints_deg(const xmatrix<>& waypoints_deg);

    trajectory_test_fixture& set_waypoints_rad(const xmatrix<>& waypoints_rad);

    trajectory_test_fixture& set_max_velocity(const xvector<>& max_vel);

    trajectory_test_fixture& set_max_acceleration(const xvector<>& max_acc);

    trajectory_test_fixture& set_max_blend_deviation(double max_dev);

    trajectory_test_fixture& expect_duration(trajectory::seconds duration, std::optional<double> tolerance_percent = std::nullopt);

    trajectory_test_fixture& expect_integration_point_count(size_t count);

    trajectory_test_fixture& expect_path_length(arc_length length, std::optional<double> tolerance_percent = std::nullopt);

    trajectory_test_fixture& enable_legacy_comparison();

    trajectory_test_fixture& allow_any_events();

    trajectory_test_fixture& disable_joint_kinematics_validation();

    trajectory_test_fixture& set_legacy_path_tolerance(double tolerance_percent);

    trajectory_test_fixture& set_legacy_duration_tolerance(double tolerance_percent);

    trajectory_test_fixture& enable_json_output(std::string filename);

    trajectory_test_fixture& enable_json_output_on_failure(std::string filename);

    trajectory_test_fixture& enable_event_collection();

    trajectory_test_fixture& suppress_create_failure_assertions();

    void try_legacy_comparison(const xmatrix<>& waypoints);

    void validate_against_legacy(const trajectory& traj);

    trajectory create_and_validate();
};

/// Constraint profile for parameterized trajectory testing.
struct constraint_profile {
    std::string name;
    xvector<> max_velocity;
    xvector<> max_acceleration;
};

/// Print operator for Boost.Test data framework.
std::ostream& operator<<(std::ostream& os, const constraint_profile& profile);

}  // namespace viam::trajex::totg::test

// Equality operators for trajectory event types. Placed in viam::trajex::totg so
// ADL finds them for types nested in trajectory, which lives in that namespace.
// They live in test_utils.hpp rather than the library headers to avoid committing
// to them as part of the public ABI.

namespace viam::trajex::totg {

bool operator==(const trajectory::integration_observer::started_forward_event& a,
                const trajectory::integration_observer::started_forward_event& b) noexcept;

bool operator==(const trajectory::integration_observer::limit_hit_event& a,
                const trajectory::integration_observer::limit_hit_event& b) noexcept;

bool operator==(const trajectory::integration_observer::started_backward_event& a,
                const trajectory::integration_observer::started_backward_event& b) noexcept;

bool operator==(const trajectory::integration_observer::splice_event& a, const trajectory::integration_observer::splice_event& b) noexcept;

}  // namespace viam::trajex::totg
