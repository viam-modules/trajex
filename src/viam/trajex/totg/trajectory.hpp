#pragma once

#include <chrono>
#include <concepts>
#include <cstddef>
#include <exception>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <utility>

#include <viam/trajex/kinematics/chain.hpp>
#include <viam/trajex/totg/export.hpp>
#include <viam/trajex/totg/path.hpp>
#include <viam/trajex/types/arc_acceleration.hpp>
#include <viam/trajex/types/arc_length.hpp>
#include <viam/trajex/types/arc_velocity.hpp>
#include <viam/trajex/types/epsilon.hpp>
#include <viam/trajex/types/xt.hpp>

namespace viam::trajex::totg {

///
/// Implementation details for trajectory types.
///
namespace trajectory_details {

///
/// Concept for a cursor that samplers and sample ranges can drive.
///
/// A cursor is a position on some clock running from zero to `duration()`. `seek` moves it, and
/// `sample` reports the trajectory at that position on the cursor's own clock: the sample's time,
/// velocity and acceleration are all with respect to that clock. Seeking past `duration()`
/// leaves the cursor equal to `std::default_sentinel`.
///
/// `trajectory::cursor` models this on the trajectory's own clock. Cursors layered on top of
/// another cursor, such as `time_scaled_cursor`, model it on a different one.
///
/// Consumers must only ever seek a cursor forward. A cursor whose clock maps onto its inner one
/// through state that evolves with time, as a dynamically varying time scale would, cannot seek
/// backward, so nothing that consumes cursors may depend on it.
///
template <typename C, typename Sample>
concept sampling_cursor = std::copyable<C> && requires(C& c, const C& cc, Sample& into, std::chrono::duration<double> t) {
    { cc.time() } -> std::same_as<std::chrono::duration<double>>;
    { cc.duration() } -> std::same_as<std::chrono::duration<double>>;
    c.seek(t);
    cc.sample(into);
    { cc == std::default_sentinel } -> std::convertible_to<bool>;
};

///
/// Generic sampler strategy concept.
///
/// A sampler decides the next sample time given cursor state.
/// Parameterized to work with any cursor and sample types.
///
/// `advance` is the primitive: it positions the cursor at the next sample time and reports
/// whether there was one. `next` is built on top of it and produces the sample as a value.
/// Ranges use `advance` so they can refill storage they already own, where `next` must build a
/// new sample per call.
///
template <typename S, typename Cursor, typename Sample>
concept sampler = requires(S s, Cursor& c) {
    { s.advance(c) } -> std::same_as<bool>;
    { s.next(c) } -> std::convertible_to<std::optional<Sample>>;
};

///
/// Sampler strategy concept for samplers that know how many samples they have left.
///
/// `remaining` reports how many samples the sampler has yet to produce. That lets a caller see
/// that the next sample will be the last before taking it, which a single-pass range alone only
/// reveals by stepping past the end. A sampler whose sample count is not known ahead of time,
/// such as an adaptive one, can model `sampler` without modeling this.
///
template <typename S, typename Cursor, typename Sample>
concept sized_sampler = sampler<S, Cursor, Sample> && requires(const S& s) {
    { s.remaining() } -> std::same_as<std::size_t>;
};

}  // namespace trajectory_details

///
/// Time-parameterized trajectory.
///
/// Result of time-optimal path parameterization.
/// Provides queries for position, velocity, and acceleration at any time.
///
/// **Note**: Cannot be default-constructed. Must be created via trajectory::create().
///
class VIAM_TRAJEX_TOTG_API trajectory {
   public:
    ///
    /// Time duration in seconds (as floating point).
    ///
    using seconds = std::chrono::duration<double>;

    ///
    /// Sample from a trajectory.
    ///
    struct sample {
        seconds time{};           ///< Sample time
        arc_length s{0.0};        ///< Arc length on the path at sample time
        xvector<> configuration;  ///< Configuration at sample time
        xvector<> velocity;       ///< Velocity at sample time
        xvector<> acceleration;   ///< Acceleration at sample time
    };

    // Forward declaration for observer interface.
    class integration_observer;

    // Forward declaration for event observer interface.
    class integration_event_observer;

    ///
    /// TCP (tool center point) limits. Currently constrains linear TCP speed.
    ///
    /// The evaluator reports, at a point on the path, the ratio of the TCP's linear speed to the
    /// arc velocity s_dot. That ratio is ||J_v(q)*f'(s)||, the distance the TCP moves per unit of
    /// arc length, and the evaluator also reports its derivative along the path. The TCP's limit
    /// on arc velocity is max_linear_speed divided by the ratio, and the slope of that limit in
    /// the phase plane follows from the derivative. Forward integration, backward integration,
    /// and bisection each query at the arc position under examination, so successive calls do
    /// not advance monotonically along the path.
    ///
    /// Where the TCP does not move relative to the path, the ratio is zero and its derivative does
    /// not exist, and the evaluator returns nothing. The TCP does not constrain there. Anything the
    /// evaluator does return must be finite, with a non-negative ratio, and integration throws if it
    /// is not, since that is a broken evaluator rather than a singularity.
    ///
    /// Units are the caller's. max_linear_speed must be expressed in the length unit the evaluator
    /// measures the TCP's motion in, per second. Nothing here checks that they agree.
    ///
    struct tcp_limits {
        ///
        /// The ratio of the TCP's linear speed to the arc velocity at a point on the path, and
        /// its derivative along the path.
        ///
        struct linear_speed_per_arc_velocity {
            double value = 0.0;                  ///< ||J_v(q)*f'(s)||, finite and non-negative
            double arc_length_derivative = 0.0;  ///< Derivative of value with respect to arc length, finite
        };

        ///
        /// Builds the evaluator from a kinematic chain.
        ///
        /// The capped point is the origin of the chain's last frame.
        ///
        /// @param chain Chain describing the arm and whatever it carries
        /// @param max_linear_speed Cap on TCP linear speed, in the length unit of the chain's
        ///        translations per second
        /// @return A limits object whose evaluator computes the ratio from the chain
        ///
        [[nodiscard]] static tcp_limits from(kinematics::chain chain, double max_linear_speed);

        /// Zero-initialized so a default-constructed limit fails validation deterministically
        /// instead of reading an indeterminate value.
        double max_linear_speed = 0.0;

        /// Maps (q, q_prime, q_double_prime) at a point on the path to the ratio and its derivative,
        /// or to nothing where the TCP does not move relative to the path.
        std::function<std::optional<linear_speed_per_arc_velocity>(const xvector<>&, const xvector<>&, const xvector<>&)> evaluator;
    };

    ///
    /// Options for trajectory generation via TOTG algorithm.
    ///
    struct options {
        ///
        /// Maximum velocity per DOF (units match configuration space).
        ///
        xrank_checked<xvector<>> max_velocity;

        ///
        /// Maximum acceleration per DOF (units match configuration space).
        ///
        xrank_checked<xvector<>> max_acceleration;

        ///
        /// Default integration time step for phase plane integration.
        ///
        /// Paper (Table I) recommends 0.001s (1ms) as good balance of accuracy vs speed.
        ///
        static constexpr seconds k_default_delta{0.001};

        ///
        /// Default epsilon for numerical comparisons.
        ///
        static constexpr class epsilon k_default_epsilon{1e-6};

        ///
        /// Integration time step for phase plane integration.
        ///
        /// Smaller values result in more accurate but slower computation.
        ///
        seconds delta{k_default_delta};

        ///
        /// Numerical comparison epsilon.
        ///
        class epsilon epsilon{k_default_epsilon};

        ///
        /// Observer for integration events (optional).
        ///
        /// Receives notifications about algorithm phases: forward/backward integration,
        /// limit curve hits, and trajectory extension. Enables testing and streaming.
        ///
        trajectory::integration_observer* observer = nullptr;

        ///
        /// Optional TCP (tool center point) limits.
        ///
        /// When set, constrains the linear TCP speed in addition to the per-DOF
        /// joint velocity/acceleration limits. This is `Extension 1`: the Kunz &
        /// Stilman paper does not treat Cartesian constraints. See README.md.
        ///
        std::optional<tcp_limits> tcp = std::nullopt;
    };

    ///
    /// Classification of switching points in TOTG algorithm.
    ///
    /// Switching points mark locations where forward integration transitions
    /// to backward integration. Different types require different handling.
    ///
    enum class switching_point_kind : std::uint8_t {
        k_path_begin,                    ///< Natural initiation at path start
        k_discontinuous_curvature,       ///< Acceleration case 1 (Eq 38): f''(s) discontinuous
        k_nondifferentiable_extremum,    ///< Acceleration case 2 (Eq 39): f'_i(s) = 0
        k_velocity_escape,               ///< Velocity case 1 (Eq 40): can escape below velocity curve
        k_discontinuous_velocity_limit,  ///< Equations 41-42: velocity limit discontinuous
        k_path_end,                      ///< Natural termination at path end
    };

    ///
    /// Position in phase plane (s, s_dot) space.
    ///
    /// Represents a point in the 2D phase plane used by TOTG algorithm.
    /// Arc length s on the horizontal axis, path velocity s_dot on the vertical axis.
    ///
    struct phase_point {
        arc_length s;        ///< Arc length position on path
        arc_velocity s_dot;  ///< Path velocity (ds/dt)

        friend constexpr bool operator==(const phase_point&, const phase_point&) = default;
    };

    ///
    /// Kinematic state during integration (position, velocity, acceleration).
    ///
    /// Represents the full state during phase plane integration: position and
    /// velocity in the phase plane, plus path acceleration.
    ///
    /// @note: Does not inherit from `phase_point`, though it could, because it
    ///        frustrates use of designated initializers.
    ///
    struct phase_state {
        arc_length s;             ///< Arc length position on path
        arc_velocity s_dot;       ///< Path velocity (ds/dt)
        arc_acceleration s_ddot;  ///< Path acceleration (d^2s/dt^2)

        friend constexpr bool operator==(const phase_state&, const phase_state&) = default;
    };

    ///
    /// Integration point from phase plane TOTG algorithm.
    ///
    /// Stores time and kinematic state (s, s_dot, s_ddot) from integration.
    /// Path geometry (q, q', q'') is queried on-demand during sampling for exact results.
    /// This is more accurate than storing and interpolating joint-space values, since
    /// the path knows exact circular blend geometry.
    ///
    struct integration_point {
        seconds time;             ///< Time at this integration point
        arc_length s;             ///< Arc length position on path
        arc_velocity s_dot;       ///< Path velocity (ds/dt)
        arc_acceleration s_ddot;  ///< Path acceleration (d^2s/dt^2)

        friend constexpr bool operator==(const integration_point&, const integration_point&) = default;
    };

    ///
    /// Phase plane velocity limits at a given path position.
    ///
    /// Encapsulates the two types of velocity constraints from TOTG:
    /// acceleration-limited (centripetal) and velocity-limited (direct).
    /// See Kunz & Stilman equations 31 and 36.
    ///
    struct velocity_limits {
        arc_velocity s_dot_max_acc;  ///< Maximum velocity from acceleration constraints
        arc_velocity s_dot_max_vel;  ///< Maximum velocity from velocity constraints
    };

    ///
    /// Component velocity limits at a path position, for diagnostics and visualization.
    ///
    /// Separates the combined velocity limit (see velocity_limits) into its two contributors so
    /// each curve, and where they cross, can be inspected independently.
    ///
    struct velocity_limit_components {
        arc_velocity joint;  ///< Per-DOF joint velocity limit (Kunz & Stilman Eq. 36)
        arc_velocity tcp;    ///< TCP Cartesian speed limit folded to path velocity, or +inf when no TCP limit is set
    };

    ///
    /// Combined velocity limits together with their joint and TCP components.
    ///
    /// Equivalent to get_velocity_limits() and get_velocity_limit_components() at the same cursor,
    /// but calls the TCP evaluator only once. For diagnostics that emit both the combined curve
    /// and its components.
    ///
    struct velocity_limits_detail {
        velocity_limits limits;                ///< Acceleration limit and the combined velocity limit, min(joint, tcp)
        velocity_limit_components components;  ///< The joint and TCP contributors to that combined limit
    };

    ///
    /// Phase plane acceleration bounds at a given position and velocity.
    ///
    /// Encapsulates the feasible range of path acceleration given current path
    /// velocity and joint acceleration constraints.
    /// See Kunz & Stilman equations 22-23.
    ///
    struct acceleration_bounds {
        arc_acceleration s_ddot_min;  ///< Minimum feasible path acceleration
        arc_acceleration s_ddot_max;  ///< Maximum feasible path acceleration
    };

    ///
    /// Collection of integration points from TOTG phase plane integration.
    ///
    /// Represents the time-parameterization of a path as a sequence of
    /// (time, arc_length, velocity, acceleration) samples from forward/backward
    /// integration in the phase plane.
    ///
    using integration_points = std::vector<integration_point>;

    ///
    /// Creates time-optimal trajectory from path.
    ///
    /// Computes TOTG time-parameterization respecting velocity/acceleration limits.
    /// If test_points are provided, bypasses TOTG for testing with known integration data.
    ///
    /// @param p Path to time-parameterize (moved into trajectory)
    /// @param opt Trajectory generation options (moved into trajectory)
    /// @param points Optional integration points for testing (bypasses TOTG algorithm).
    ///               If provided, must be sorted by time with first point at t=0.
    /// @return Time-parameterized trajectory
    /// @throws std::invalid_argument if options.max_velocity/acceleration DOF doesn't match path DOF,
    ///         if options.delta/epsilon are non-positive, or if test_points are invalid
    ///
    [[nodiscard]] static trajectory create(path p, options opt, integration_points points = {});

    ///
    /// Gets total duration of trajectory.
    ///
    /// @return Duration
    ///
    seconds duration() const noexcept;

    ///
    /// Gets the path this trajectory was generated from.
    ///
    /// @return Reference to the source path
    ///
    const class path& path() const noexcept;

    ///
    /// Gets number of degrees of freedom.
    ///
    /// @return Number of DOF
    ///
    size_t dof() const noexcept;

    ///
    /// Gets integration points from TOTG phase plane integration.
    ///
    /// @return Reference to integration points vector
    ///
    const integration_points& get_integration_points() const noexcept;

    ///
    /// Gets options used to generate this trajectory.
    ///
    /// @return Reference to trajectory generation options
    ///
    const struct options& get_options() const noexcept;

    ///
    /// Computes phase plane velocity limits at cursor's current position.
    ///
    /// Uses path geometry from cursor and constraint limits from trajectory options
    /// to compute both acceleration-limited and velocity-limited constraints.
    /// See Kunz & Stilman equations 31 and 36.
    ///
    /// @param cursor Path cursor positioned at query location
    /// @return Velocity limits from acceleration and velocity constraints
    ///
    velocity_limits get_velocity_limits(const path::cursor& cursor) const;

    ///
    /// Computes the joint and TCP velocity limit curves separately at the cursor.
    ///
    /// The combined velocity limit returned by get_velocity_limits() is the minimum of the two.
    /// Intended for diagnostics and visualization, where the individual curves and their
    /// crossings are of interest.
    ///
    /// @param cursor Path cursor positioned at query location
    /// @return Joint and TCP velocity limit components (tcp is +inf when no TCP limit is set)
    ///
    velocity_limit_components get_velocity_limit_components(const path::cursor& cursor) const;

    ///
    /// Computes the combined velocity limits and their joint and TCP components in one evaluation.
    ///
    /// Equivalent to calling get_velocity_limits() and get_velocity_limit_components() at the same
    /// cursor, but calls the TCP evaluator only once. Intended for diagnostics that need both.
    ///
    /// @param cursor Path cursor positioned at query location
    /// @return Acceleration limit, combined velocity limit, and the joint and TCP components
    ///
    velocity_limits_detail get_velocity_limits_detail(const path::cursor& cursor) const;

    ///
    /// Computes phase plane acceleration bounds at cursor's current position and velocity.
    ///
    /// Uses path geometry from cursor, current velocity, and constraint limits from
    /// trajectory options to compute the feasible range of path acceleration.
    /// See Kunz & Stilman equations 22-23.
    ///
    /// @param cursor Path cursor positioned at query location
    /// @param s_dot Current path velocity
    /// @return Acceleration bounds from joint acceleration constraints
    /// @throws std::runtime_error if bounds are infeasible (shouldn't happen with valid trajectories)
    ///
    acceleration_bounds get_acceleration_bounds(const path::cursor& cursor, arc_velocity s_dot) const;

    ///
    /// Computes phase plane velocity limits on a given segment at an arc length.
    ///
    /// A cursor on a segment boundary resolves to the outgoing segment. Passing the incoming segment
    /// here evaluates the limits on the side through which a trajectory arrives at the boundary.
    ///
    /// @param segment Segment to evaluate on
    /// @param s Arc length within `[segment.start(), segment.end()]`
    /// @return Velocity limits from acceleration and velocity constraints
    /// @throws std::out_of_range if `s` lies outside the segment
    ///
    velocity_limits get_velocity_limits(const path::segment::view& segment, arc_length s) const;

    ///
    /// Computes the joint and TCP velocity limit curves separately on a given segment at an arc length.
    ///
    /// This is the cursor overload evaluated on `segment`. See
    /// get_velocity_limits(const path::segment::view&, arc_length) for why a segment is given.
    ///
    /// @param segment Segment to evaluate on
    /// @param s Arc length within `[segment.start(), segment.end()]`
    /// @return Joint and TCP velocity limit components (tcp is +inf when no TCP limit is set)
    /// @throws std::out_of_range if `s` lies outside the segment
    ///
    velocity_limit_components get_velocity_limit_components(const path::segment::view& segment, arc_length s) const;

    ///
    /// Computes the combined velocity limits and their joint and TCP components in one evaluation,
    /// on a given segment at an arc length.
    ///
    /// This is the cursor overload evaluated on `segment`. See
    /// get_velocity_limits(const path::segment::view&, arc_length) for why a segment is given.
    ///
    /// @param segment Segment to evaluate on
    /// @param s Arc length within `[segment.start(), segment.end()]`
    /// @return Acceleration limit, combined velocity limit, and the joint and TCP components
    /// @throws std::out_of_range if `s` lies outside the segment
    ///
    velocity_limits_detail get_velocity_limits_detail(const path::segment::view& segment, arc_length s) const;

    ///
    /// Computes phase plane acceleration bounds on a given segment at an arc length and velocity.
    ///
    /// This is the cursor overload evaluated on `segment`. See
    /// get_velocity_limits(const path::segment::view&, arc_length) for why a segment is given.
    ///
    /// @param segment Segment to evaluate on
    /// @param s Arc length within `[segment.start(), segment.end()]`
    /// @param s_dot Path velocity
    /// @return Acceleration bounds from joint acceleration constraints
    /// @throws std::out_of_range if `s` lies outside the segment
    /// @throws std::runtime_error if bounds are infeasible
    ///
    acceleration_bounds get_acceleration_bounds(const path::segment::view& segment, arc_length s, arc_velocity s_dot) const;

    ///
    /// Samples trajectory at given time.
    ///
    /// @param t Time
    /// @return Sample containing time, position, velocity, and acceleration
    ///
    struct sample sample(seconds t) const;

    ///
    /// Cursor for efficient sequential trajectory sampling.
    ///
    class cursor;

    ///
    /// Range over trajectory samples using a sampler strategy.
    ///
    /// Provides begin()/end() semantics for range-based iteration.
    /// Compatible with C++20 ranges and legacy algorithms.
    /// Implementation defined after trajectory::cursor.
    ///
    /// The sampler drives a cursor of type `C`, by default this trajectory's own cursor. Any
    /// cursor modeling `trajectory_details::sampling_cursor` can be used instead, such as a
    /// `time_scaled_cursor`, in which case the samples are on that cursor's clock.
    ///
    /// Example:
    /// @code
    ///   for (auto s : traj.samples(uniform_sampler{seconds{0.01}})) {
    ///       // Process sample
    ///   }
    /// @endcode
    ///
    template <typename S, typename C = cursor>
    class sampled;  // Forward declaration, defined after cursor

    ///
    /// Creates a sampled range over this trajectory.
    ///
    /// @tparam S Sampler type satisfying the trajectory_details::sampler concept
    /// @param s Sampler strategy
    /// @return Range over samples determined by the sampler
    ///
    template <trajectory_details::sampler<cursor, struct sample> S>
    [[nodiscard]] sampled<S> samples(S s) const;

    ///
    /// Creates a cursor for manual sequential sampling.
    ///
    /// @return Cursor initialized to trajectory start (t=0)
    ///
    [[nodiscard]] cursor create_cursor() const;

   private:
    // Private constructor for completed trajectories with validated integration points
    VIAM_TRAJEX_TOTG_HIDDEN trajectory(class path p, struct options opt, integration_points points);

    // Private constructor for in-progress trajectory building (integration points added incrementally)
    VIAM_TRAJEX_TOTG_HIDDEN trajectory(class path p, struct options opt);

    // Geometric path
    class path path_;

    // Options used to generate this trajectory
    struct options options_;

    // Time parameterization from TOTG integration
    integration_points integration_points_;

    // The path(s) not taken
    std::vector<integration_points> frosts_;

    // Total trajectory duration
    seconds duration_{seconds{0.0}};
};

///
/// Observer for high-level trajectory integration events.
///
/// Receives notifications about major algorithm phases and decisions during
/// TOTG trajectory generation. Useful for testing algorithm correctness.
///
class trajectory::integration_observer {
   protected:
    integration_observer();

   public:
    ///
    /// Destructor.
    ///
    virtual ~integration_observer();

    ///
    /// Event fired when forward integration starts or resumes.
    ///
    struct started_forward_event {
        phase_point start;  ///< Phase plane position where integration starts
    };

    ///
    /// Called when forward integration starts or resumes.
    ///
    /// @param traj Trajectory being integrated
    /// @param event Event data containing starting position
    ///
    virtual void on_started_forward_integration(const trajectory& traj, started_forward_event event) = 0;

    ///
    /// Event fired when integration detects exceeding a limit curve.
    ///
    /// Contains the infeasible candidate point that would exceed limits,
    /// not a point on the limit curve itself.
    ///
    struct limit_hit_event {
        phase_point breach;          ///< Infeasible candidate point (exceeds limit)
        arc_velocity s_dot_max_acc;  ///< Maximum velocity from acceleration constraints
        arc_velocity s_dot_max_vel;  ///< Maximum velocity from velocity constraints
    };

    ///
    /// Called when integration detects that the next step would exceed a limit curve.
    ///
    /// The phase_point represents the INFEASIBLE candidate point that would exceed
    /// the limit, not a point on the limit curve itself. The algorithm will transition
    /// to curve following or switching point search to handle this condition.
    ///
    /// @param traj Trajectory being integrated
    /// @param event Event data containing breach point and limit values
    ///
    virtual void on_hit_limit_curve(const trajectory& traj, limit_hit_event event) = 0;

    ///
    /// Event fired when backward integration starts from a switching point.
    ///
    struct started_backward_event {
        phase_point start;          ///< Phase plane position of switching point
        switching_point_kind kind;  ///< Classification of switching point
    };

    ///
    /// Called when backward integration starts from a switching point.
    ///
    /// @param traj Trajectory being integrated
    /// @param event Event data containing switching point position
    ///
    virtual void on_started_backward_integration(const trajectory& traj, started_backward_event event) = 0;

    ///
    /// Event fired when trajectory is extended with finalized integration points.
    ///
    /// Occurs after backward integration finds an intersection with the forward
    /// trajectory.
    ///
    /// Contains the pruned forward integration points that were replaced by
    /// backward-integrated points with lower (more conservative) velocities.
    ///
    struct splice_event {
        ///
        /// Range of integration points that were pruned from the forward trajectory.
        ///
        /// These points represent an over-optimistic forward integration that
        /// didn't account for deceleration to a switching point. They've been
        /// replaced by more conservative backward-integrated points.
        ///
        std::ranges::subrange<trajectory::integration_points::const_iterator> pruned;
    };

    ///
    /// Called when trajectory has been extended with finalized integration points.
    ///
    /// May be called multiple times during generation as the trajectory is incrementally
    /// built. Final call occurs when trajectory reaches path end (last s == path.length()).
    ///
    /// Enables streaming/incremental processing of finalized trajectory segments.
    ///
    /// The finalized phase plane position and duration can be obtained from
    /// the trajectory itself (last integration point and trajectory.duration()).
    ///
    /// @param traj Trajectory with finalized integration points up to current position
    /// @param event Event data containing pruned integration points
    ///
    virtual void on_trajectory_extended(const trajectory& traj, splice_event event) = 0;

    ///
    /// Called when trajectory generation fails with an exception.
    ///
    /// Fired from a try/catch in trajectory::create during stack unwinding.
    /// Provides the invalid trajectory (path, options, and integration points
    /// accumulated before failure) for diagnostic use (e.g., phase plane visualization).
    /// The invalid trajectory's options contain max_velocity and max_acceleration,
    /// enabling limit curve computation for a complete diagnostic plot.
    ///
    /// @param error Exception that caused the failure
    /// @param invalid Invalid trajectory at time of failure, or null if unavailable
    ///
    virtual void on_failed(std::exception_ptr error, std::shared_ptr<const trajectory> invalid) noexcept = 0;
};

///
/// A trajectory event observer which forwards all events to a single handler taking a variant. Useful if you
/// want to handle all events uniformly (e.g. storing them).
///
class trajectory::integration_event_observer : public trajectory::integration_observer {
   protected:
    integration_event_observer();

   public:
    ~integration_event_observer() override;

    using event = std::variant<started_forward_event, limit_hit_event, started_backward_event, splice_event>;

    void on_started_forward_integration(const trajectory& traj, started_forward_event event) final;

    void on_hit_limit_curve(const trajectory& traj, limit_hit_event event) final;

    void on_started_backward_integration(const trajectory& traj, started_backward_event event) final;

    void on_trajectory_extended(const trajectory& traj, splice_event event) final;

    ///
    /// Called for all integration events with event type as variant.
    ///
    /// Override this method to handle all event types uniformly. All specific
    /// event callbacks (on_started_forward_integration, on_hit_limit_curve, etc.)
    /// are marked final and forward to this method.
    ///
    /// @param traj Trajectory being integrated
    /// @param ev Event variant containing one of the event types
    ///
    virtual void on_event(const trajectory& traj, event ev) = 0;
};

///
/// Cursor for efficient sequential trajectory sampling.
///
/// Maintains position and dual hint state for O(1) amortized sequential access:
/// - Time hint: Iterator into samples_ vector for O(1) time lookups
/// - Path hint: Embedded path::cursor::rich for O(1) path geometry queries, reusing its storage
///
/// Sequential sampling (the common case) is O(1) amortized because both hints
/// follow along as the cursor advances through time.
///
/// Samplers control cursor advancement to implement different sampling strategies.
///
class trajectory::cursor {
   public:
    ///
    /// Gets the trajectory this cursor is traversing.
    ///
    /// @return Reference to parent trajectory
    ///
    const class trajectory& trajectory() const noexcept;

    ///
    /// Gets current time position.
    ///
    /// @return Current time along trajectory
    ///
    seconds time() const noexcept;

    ///
    /// Gets the duration of the trajectory this cursor is traversing.
    ///
    /// @return Duration of the trajectory
    ///
    seconds duration() const noexcept;

    ///
    /// Samples trajectory at current cursor position.
    ///
    /// Interpolates (s, s_dot, s_ddot) from stored samples, then queries path for exact
    /// geometry at interpolated arc length. Uses dual hints for O(1) amortized access.
    ///
    /// @return Sample at current time
    /// @throws std::out_of_range if cursor is at sentinel position or before start
    ///
    struct trajectory::sample sample() const;

    ///
    /// Samples trajectory at current cursor position into caller-provided storage.
    ///
    /// The value-returning overload allocates three arrays per call. Come through here instead
    /// and a sampling run of any length costs a fixed number of allocations. Arrays already
    /// sized to the degrees of freedom are written in place, others are resized first.
    ///
    /// @param into Destination sample, overwritten entirely
    /// @throws std::out_of_range if cursor is at sentinel position or before start
    ///
    void sample(struct trajectory::sample& into) const;

    ///
    /// Seeks cursor to specific time (absolute positioning).
    ///
    /// Sets cursor position to target time. Clamps to [0, infinity).
    /// If target exceeds duration, cursor is set to infinity (sentinel position).
    ///
    /// @param t Absolute time to move to
    /// @return Reference to this cursor for method chaining
    ///
    cursor& seek(seconds t);

    ///
    /// Seeks cursor by time delta (relative positioning).
    ///
    /// Advances cursor by time offset. Clamps to [0, infinity).
    /// If result exceeds duration, cursor is set to infinity (sentinel position).
    ///
    /// @param dt Time offset to move by
    /// @return Reference to this cursor for method chaining
    ///
    cursor& seek_by(seconds dt);

    ///
    /// Gets sentinel for end-of-trajectory comparison.
    ///
    /// Returns a sentinel value that compares equal to cursors positioned
    /// past the end of the trajectory. Useful for detecting when iteration
    /// should stop.
    ///
    /// @return Sentinel value for comparison
    ///
    std::default_sentinel_t end() const noexcept;

    ///
    /// Compares cursor with end sentinel.
    ///
    /// @param c Cursor to compare
    /// @return True if cursor is at sentinel position (past end or invalid)
    ///
    friend VIAM_TRAJEX_TOTG_API bool operator==(const cursor& c, std::default_sentinel_t) noexcept;

    ///
    /// Compares end sentinel with cursor (reversed order).
    ///
    /// @param c Cursor to compare
    /// @return True if cursor is at sentinel position (past end or invalid)
    ///
    friend VIAM_TRAJEX_TOTG_API bool operator==(std::default_sentinel_t, const cursor& c) noexcept;

   private:
    friend class trajectory;
    VIAM_TRAJEX_TOTG_HIDDEN explicit cursor(const class trajectory* traj);

    // Helper to update path cursor position after time hint is updated
    VIAM_TRAJEX_TOTG_HIDDEN void update_path_cursor_position_(seconds t);

    const class trajectory* traj_;
    seconds time_{seconds{0.0}};

    // Hint for O(1) amortized time lookups in integration_points_ vector
    // Points to the integration point at or before current time_
    // Maintained by seek/seek_by to avoid repeated binary searches
    std::vector<integration_point>::const_iterator time_hint_;

    // Path cursor for O(1) amortized path geometry queries
    // Positioned at interpolated arc length corresponding to current time_
    // Invariant: After seek(), path_cursor_ is at the s corresponding to time_
    //
    // Rich rather than plain: a sampling run reads all three geometry components per sample,
    // and a plain cursor allocates a fresh array for each.
    path::cursor::rich path_cursor_;
};

///
/// Range over trajectory samples using a sampler strategy.
///
template <typename S, typename C>
class trajectory::sampled : public std::ranges::view_interface<trajectory::sampled<S, C>> {
   public:
    ///
    /// Iterator over trajectory samples.
    ///
    class iterator;

    ///
    /// Constructs a range in which `sampler` drives `cursor`.
    ///
    /// `trajectory::samples` builds one over the trajectory's own cursor. Construct one directly
    /// to sample through a different cursor, such as a `time_scaled_cursor`.
    ///
    /// @param cursor Cursor to sample through, copied by each iterator
    /// @param sampler Sampler deciding where the cursor goes
    ///
    sampled(C cursor, S sampler);

    ///
    /// Gets begin iterator.
    ///
    /// @return Iterator to first sample
    ///
    iterator begin();

    ///
    /// Gets end sentinel.
    ///
    /// @return Sentinel past last sample
    ///
    std::default_sentinel_t end() const noexcept;

   private:
    C cursor_;
    S sampler_;
};

///
/// Iterator over trajectory samples.
///
template <typename S, typename C>
class trajectory::sampled<S, C>::iterator {
   public:
    // NOTE: Potentially, the sampler could describe its iterator tag and we would just
    // forward that here. For now, the only sampler we have has input semantics.
    using iterator_category = std::input_iterator_tag;
    using value_type = struct trajectory::sample;
    using difference_type = std::ptrdiff_t;
    using pointer = const struct trajectory::sample*;
    using reference = const struct trajectory::sample&;

    ///
    /// Dereferences to get current sample.
    ///
    /// @return Current sample
    ///
    const struct trajectory::sample& operator*() const noexcept;

    ///
    /// Arrow operator for member access.
    ///
    /// @return Pointer to current sample
    ///
    const struct trajectory::sample* operator->() const noexcept;

    ///
    /// Pre-increments to next sample.
    ///
    /// @return Reference to this
    ///
    iterator& operator++();

    ///
    /// Post-increments to next sample.
    ///
    /// @return Iterator to previous position
    ///
    iterator operator++(int);

    ///
    /// Compares with end sentinel.
    ///
    /// @return True if at end
    ///
    bool operator==(std::default_sentinel_t) const noexcept;

    ///
    /// Compares with other iterator.
    ///
    /// @param other Iterator to compare with
    /// @return True if iterators are equal
    ///
    bool operator==(const iterator& other) const noexcept;

    ///
    /// Gets the number of samples from this iterator to the end, counting the current one.
    ///
    /// Available only when the sampler is a `sized_sampler`. With it, the iterator models
    /// `std::sized_sentinel_for<std::default_sentinel_t, iterator>`, as `std::counted_iterator`
    /// does, so a caller can tell how many samples are left without stepping past the end.
    ///
    /// @param it Iterator to measure from
    /// @return Samples left, including the one `it` refers to
    ///
    friend difference_type operator-(std::default_sentinel_t, const iterator& it) noexcept
        requires trajectory_details::sized_sampler<S, C, struct trajectory::sample>
    {
        if (!it.current_.has_value()) {
            return 0;
        }
        return static_cast<difference_type>(it.sampler_->remaining()) + 1;
    }

    ///
    /// Gets the negated number of samples from this iterator to the end.
    ///
    /// @param it Iterator to measure from
    /// @return Negation of `std::default_sentinel - it`
    ///
    friend difference_type operator-(const iterator& it, std::default_sentinel_t) noexcept
        requires trajectory_details::sized_sampler<S, C, struct trajectory::sample>
    {
        return -(std::default_sentinel - it);
    }

   private:
    friend class sampled;
    iterator(C cursor, S* sampler);

    // Advances the sampler and refills `current_` in place, or disengages it when the sampler
    // is exhausted. Filling through the engaged optional is what preserves the sample's storage
    // across steps. Assigning a new optional would not.
    void fill_or_disengage_();

    C cursor_;
    S* sampler_;
    std::optional<struct trajectory::sample> current_;
};

// Implementation of trajectory::samples() factory method

template <trajectory_details::sampler<trajectory::cursor, struct trajectory::sample> S>
trajectory::sampled<S> trajectory::samples(S s) const {
    return sampled<S>{create_cursor(), std::move(s)};
}

// Implementation of trajectory::sampled methods

template <typename S, typename C>
trajectory::sampled<S, C>::sampled(C cursor, S sampler) : cursor_{std::move(cursor)}, sampler_{std::move(sampler)} {}

template <typename S, typename C>
typename trajectory::sampled<S, C>::iterator trajectory::sampled<S, C>::begin() {
    return iterator{cursor_, &sampler_};  // Copy cursor for independent iteration
}

template <typename S, typename C>
std::default_sentinel_t trajectory::sampled<S, C>::end() const noexcept {
    return std::default_sentinel;
}

// Implementation of trajectory::sampled::iterator methods

// Engaged once here and refilled in place from then on, disengaged only at exhaustion. This
// once assigned a fresh optional per step, which cost three allocations per sample for storage
// the iterator never stopped owning.
template <typename S, typename C>
trajectory::sampled<S, C>::iterator::iterator(C cursor, S* sampler) : cursor_{std::move(cursor)}, sampler_{sampler} {
    current_.emplace();
    fill_or_disengage_();
}

template <typename S, typename C>
void trajectory::sampled<S, C>::iterator::fill_or_disengage_() {
    if (sampler_->advance(cursor_)) {
        cursor_.sample(*current_);
    } else {
        current_.reset();
    }
}

template <typename S, typename C>
const struct trajectory::sample& trajectory::sampled<S, C>::iterator::operator*() const noexcept {
    return *current_;
}

template <typename S, typename C>
const struct trajectory::sample* trajectory::sampled<S, C>::iterator::operator->() const noexcept {
    return &*current_;
}

template <typename S, typename C>
typename trajectory::sampled<S, C>::iterator& trajectory::sampled<S, C>::iterator::operator++() {
    fill_or_disengage_();
    return *this;
}

template <typename S, typename C>
typename trajectory::sampled<S, C>::iterator trajectory::sampled<S, C>::iterator::operator++(int) {
    iterator tmp = *this;
    ++(*this);
    return tmp;
}

template <typename S, typename C>
bool trajectory::sampled<S, C>::iterator::operator==(std::default_sentinel_t) const noexcept {
    return !current_.has_value();
}

template <typename S, typename C>
bool trajectory::sampled<S, C>::iterator::operator==(const iterator& other) const noexcept {
    // Two iterators are equal if they're both at end, or both have same time position
    if (!current_.has_value() && !other.current_.has_value()) {
        return true;
    }
    if (current_.has_value() && other.current_.has_value()) {
        return current_->time == other.current_->time;
    }
    return false;
}

///
/// ADL-findable end sentinel for trajectory::cursor.
///
/// Returns a sentinel value that can be compared with cursors to detect
/// end-of-trajectory. This free function enables ADL and provides an
/// alternative to the member function cursor.end().
///
/// @param c Cursor (unused, for ADL only)
/// @return Sentinel value for comparison
///
constexpr std::default_sentinel_t end(const trajectory::cursor&) noexcept {
    return std::default_sentinel;
}

static_assert(trajectory_details::sampling_cursor<trajectory::cursor, struct trajectory::sample>);

}  // namespace viam::trajex::totg
