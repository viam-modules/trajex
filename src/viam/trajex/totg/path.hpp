#pragma once

#include <bitset>
#include <compare>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <ranges>
#include <span>
#include <utility>
#include <variant>
#include <vector>

#include <viam/trajex/totg/export.hpp>
#include <viam/trajex/totg/waypoint_accumulator.hpp>
#include <viam/trajex/types/arc_length.hpp>
#include <viam/trajex/types/xt.hpp>

namespace viam::trajex::totg {

///
/// Geometric path through configuration space with linear segments and circular blends.
///
/// Provides queries for segment lookup and arc length parameterization.
///
/// **Ownership**: Owns all segment data. Safe to use after source waypoints are destroyed.
///
/// **Thread safety**: All const methods are thread-safe for concurrent access.
///
/// Example usage:
/// @code
///   // Create path from waypoints
///   xmatrix<> waypoints = {{0.0, 0.0}, {1.0, 1.0}, {2.0, 0.0}};
///   path p = path::create(waypoints);
///
///   // Query path at specific arc length
///   arc_length s{0.5};
///   auto config = p.configuration(s);
///   auto tangent = p.tangent(s);
///   auto curvature = p.curvature(s);
///
///   // Iterate over segments
///   for (const auto& view : p) {
///       view.visit([](const auto& seg_data) {
///           // Process segment data
///       });
///   }
/// @endcode
///
class VIAM_TRAJEX_TOTG_API path {
   public:
    ///
    /// Bounds the error of every configuration a path or its segments report, in ULPs.
    ///
    /// Error is measured against the exact path the waypoints and options describe, in ULPs of the
    /// coordinates where the configuration is computed: the largest magnitude among the containing
    /// segment's two ends plus the segment's length, which bounds every term summed to form a
    /// position. A query at global arc length s may err by one more ULP of s, because it is evaluated
    /// at s less the segment's start, and that subtraction rounds by up to that much.
    ///
    /// This bound and the two that follow are a specification with margin over the errors we
    /// measured, not a derivation from the arithmetic.
    ///
    static constexpr std::size_t k_position_error_bound_ulps = 8;

    ///
    /// Bounds the error of every unit tangent a path or its segments report, against the exact unit
    /// tangent, in ULPs of 1.
    ///
    static constexpr std::size_t k_tangent_error_bound_ulps = 4;

    ///
    /// Bounds the relative error of every curvature vector a path or its segments report, against the
    /// exact curvature, in ULPs.
    ///
    static constexpr std::size_t k_curvature_error_bound_ulps = 4;

    ///
    /// Geometric segment in configuration space.
    ///
    class segment {
       public:
        ///
        /// Linear segment in configuration space.
        ///
        struct linear {
            ///
            /// Constructs linear segment from start and end configurations.
            ///
            /// Computes unit_direction and length from endpoints.
            ///
            /// @param start Starting configuration
            /// @param end Ending configuration
            /// @throws std::invalid_argument if start == end
            ///
            linear(xrank_checked<xvector<>> start, const xrank_checked<xvector<>>& end);

            ///
            /// Constructs linear segment from precomputed components.
            ///
            /// Use when direction and length are already known to avoid recomputation.
            /// Caller is responsible for ensuring unit_direction is normalized and non-zero.
            ///
            /// @param start Starting configuration
            /// @param unit_direction Precomputed unit direction vector
            /// @param length Arc length (must be positive)
            /// @throws std::invalid_argument if length is not positive
            ///
            linear(xrank_checked<xvector<>> start, xrank_checked<xvector<>> unit_direction, arc_length length);

            // Stored unwrapped: the rank is settled by the time these exist, and the geometry
            // accessors read them at every integration step.
            xvector<> start;           ///< Starting configuration
            xvector<> unit_direction;  ///< Precomputed unit direction vector (normalized end-start)
            arc_length length;         ///< Precomputed length (norm of end-start)
        };

        ///
        /// Circular blend segment in configuration space.
        ///
        /// The arc is described from its apex, the midpoint of the arc, rather than from its center.
        /// With theta measured from the apex over [-angle_rads / 2, angle_rads / 2], the arc is
        /// `apex + radius * (sin(theta) * t + (1 - cos(theta)) * n)`. Every term is bounded by the
        /// arc's length, so positions on the arc are accurate to a few ULPs of the coordinates however
        /// large the radius. A center would sit a radius away and carry an error proportional to it.
        ///
        struct circular {
            ///
            /// Constructs circular arc with validation.
            ///
            /// @param apex Midpoint of the arc in configuration space
            /// @param t Unit tangent at the apex
            /// @param n Unit normal at the apex, pointing toward the center of the arc
            /// @param radius Radius of the circular arc
            /// @param angle_rads Total angle swept by arc (radians)
            /// @throws std::invalid_argument if t,n are not orthonormal to within rounding
            ///
            circular(
                xrank_checked<xvector<>> apex, xrank_checked<xvector<>> t, xrank_checked<xvector<>> n, double radius, double angle_rads);

            xvector<> apex;     ///< Midpoint of the arc in configuration space
            xvector<> t;        ///< Unit tangent at the apex
            xvector<> n;        ///< Unit normal at the apex, toward the center (perpendicular to t)
            double radius;      ///< Radius of the circular arc (units: configuration space distance)
            double angle_rads;  ///< Total angle swept by arc (units: radians)
        };

        ///
        /// View of a segment's position within the path.
        ///
        /// Provides the primary query interface for segments, mapping global path
        /// arc lengths to local segment parameters.
        ///
        class view {
           public:
            ///
            /// Constructs view from segment reference and arc length bounds.
            ///
            /// @param seg Segment to view
            /// @param start Starting arc length on path
            /// @param end Ending arc length on path
            ///
            view(const class segment& seg, arc_length start, arc_length end) noexcept;

            ///
            /// Gets the underlying segment.
            ///
            /// @return Reference to the segment
            ///
            const class segment& segment() const noexcept;

            ///
            /// Gets the starting arc length on path.
            ///
            /// @return Starting arc length
            ///
            arc_length start() const noexcept;

            ///
            /// Gets the ending arc length on path.
            ///
            /// @return Ending arc length
            ///
            arc_length end() const noexcept;

            ///
            /// Gets the length of this view.
            ///
            /// @return Length of the view (end - start)
            ///
            arc_length length() const noexcept;

            ///
            /// Checks whether there is somewhere to be inside this segment.
            ///
            /// Positions on a path are addressed by arc length, so that means a representable arc length
            /// strictly between start() and end(). A segment without one can be stepped over, but not
            /// advanced through.
            ///
            /// @return True if some representable arc length lies strictly between start() and end()
            ///
            bool has_interior() const noexcept;

            ///
            /// Checks if segment holds a specific type.
            ///
            /// @tparam T Type to check (segment::linear or segment::circular)
            /// @return True if segment holds type T
            ///
            template <typename T>
            bool is() const noexcept {
                return std::holds_alternative<T>(seg_.get().data_);
            }

            ///
            /// Visits the underlying segment variant.
            ///
            /// @tparam Visitor Callable object type
            /// @param v Visitor to apply to the segment variant
            /// @return Result of visiting the variant
            ///
            template <typename Visitor>
            decltype(auto) visit(Visitor&& v) const {
                return std::visit(std::forward<Visitor>(v), seg_.get().data_);
            }

            ///
            /// Gets configuration at global arc length.
            ///
            /// @param s Global arc length on path
            /// @return Configuration vector at arc length s
            ///
            xvector<> configuration(arc_length s) const;

            ///
            /// Gets tangent vector at global arc length.
            ///
            /// @param s Global arc length on path
            /// @return Unit tangent vector at arc length s
            ///
            xvector<> tangent(arc_length s) const;

            ///
            /// Gets curvature vector at global arc length.
            ///
            /// @param s Global arc length on path
            /// @return Curvature vector at arc length s
            ///
            xvector<> curvature(arc_length s) const;

            ///
            /// Writes configuration at global arc length into caller-provided storage.
            ///
            /// The value-returning overload allocates a fresh array per call, which the
            /// integrator cannot afford at the rate it queries geometry.
            ///
            /// @param s Global arc length on path
            /// @param out Destination, sized to the path's degrees of freedom
            /// @throws std::out_of_range if s lies outside this view's bounds
            /// @throws std::invalid_argument if out is not sized to the degrees of freedom
            ///
            void configuration(arc_length s, std::span<double> out) const;

            ///
            /// Writes tangent vector at global arc length into caller-provided storage.
            ///
            /// @param s Global arc length on path
            /// @param out Destination, sized to the path's degrees of freedom
            /// @throws std::out_of_range if s lies outside this view's bounds
            /// @throws std::invalid_argument if out is not sized to the degrees of freedom
            ///
            void tangent(arc_length s, std::span<double> out) const;

            ///
            /// Writes curvature vector at global arc length into caller-provided storage.
            ///
            /// @param s Global arc length on path
            /// @param out Destination, sized to the path's degrees of freedom
            /// @throws std::out_of_range if s lies outside this view's bounds
            /// @throws std::invalid_argument if out is not sized to the degrees of freedom
            ///
            void curvature(arc_length s, std::span<double> out) const;

            ///
            /// Finds where one coordinate of a circular segment's configuration is extremal.
            ///
            /// A coordinate is extremal where its component of the tangent is zero. A linear
            /// segment's tangent is constant, so it has no such point. For a blend arc, the root is
            /// taken on the arc's circle within a quarter turn either side of the apex, where it is
            /// unique; a blend arc turns by less than pi, so any root on the arc itself is this one.
            /// The root is reported wherever it falls, which may be off this segment: rounding can
            /// place a root that belongs at a boundary just outside it, and the caller decides what
            /// an off-segment root means. The geometry accessors throw for an off-segment arc length.
            ///
            /// @param joint Index of the coordinate
            /// @return Global arc length of the root, possibly outside [start(), end()], or nullopt if
            ///         there is none
            /// @throws std::out_of_range if joint is not less than the degrees of freedom
            ///
            std::optional<arc_length> coordinate_extremum(std::size_t joint) const;

            ///
            /// Finds the point of this segment nearest a configuration.
            ///
            /// The configuration may be anywhere: it need not lie on the segment, nor in the plane of an
            /// arc. A configuration equally near every point of an arc, on the axis through its center,
            /// is reported nearest the arc's midpoint.
            ///
            /// @param configuration Configuration to measure from, sized to the degrees of freedom
            /// @return Global arc length of the nearest point, within [start(), end()]
            /// @throws std::invalid_argument if configuration is not sized to the degrees of freedom
            ///
            arc_length nearest(std::span<const double> configuration) const;

           private:
            // Recovered from the segment's stored vectors. Only the value-returning accessors
            // need it; the filling ones take the size from the caller's span.
            VIAM_TRAJEX_TOTG_HIDDEN std::size_t dof_() const;

            // Reference to the segment
            std::reference_wrapper<const class segment> seg_;

            // Arc length bounds on path
            arc_length start_;
            arc_length end_;
        };

        ///
        /// Constructs segment from linear data.
        ///
        /// @param data Linear segment data
        ///
        explicit segment(linear data);

        ///
        /// Constructs segment from circular data.
        ///
        /// @param data Circular segment data
        ///
        explicit segment(circular data);

       private:
        using detail = std::variant<linear, circular>;

        // Variant holding either linear or circular segment data
        detail data_;
    };

    ///
    /// Options for path creation with fluent interface.
    ///
    class options {
       public:
        ///
        /// Default maximum deviation.
        ///
        static constexpr double k_default_max_deviation = 0.0;

        ///
        /// Default minimum blend curvature (1/radius in configuration space).
        ///
        static constexpr double k_default_min_blend_curvature = 1e-5;

        ///
        /// Default maximum blend curvature (1/radius in configuration space).
        ///
        static constexpr double k_default_max_blend_curvature = 1e5;

        ///
        /// Constructs options with default values.
        ///
        options();

        ///
        /// Sets maximum blend deviation.
        ///
        /// @param deviation Maximum distance blend arc can deviate from corner
        /// @return Reference to this for method chaining
        ///
        options& set_max_deviation(double deviation);

        ///
        /// Sets maximum blend deviation.
        ///
        /// @param deviation Maximum distance blend arc can deviate from corner
        /// @return Reference to this for method chaining
        /// @note Intended primarily for testing
        ///
        options& set_max_blend_deviation(double deviation);

        ///
        /// Sets maximum linear deviation for coalescing.
        ///
        /// This is `Divergent Behavior 1`: the Kunz & Stilman paper does not include this pass.
        ///
        /// @param deviation Maximum deviation for waypoint coalescing
        /// @return Reference to this for method chaining
        /// @note Intended primarily for testing
        ///
        options& set_max_linear_deviation(double deviation);

        ///
        /// Sets minimum blend curvature.
        ///
        /// Blend arcs whose natural radius would exceed 1/curvature are capped at that
        /// radius. This prevents numerically fragile enormous-radius arcs at near-collinear
        /// waypoints while keeping tangents continuous at every segment boundary, to within
        /// k_tangent_error_bound_ulps.
        ///
        /// Each arc's radius is then refit to the span the arc occupies on the path, which is its
        /// length rounded into the path's arc length, so that the arc is traversed at unit speed.
        /// The refit can carry an arc's curvature past either curvature bound, by a relative
        /// amount of at most an ULP of the arc's end, divided by the arc's length, plus an ULP
        /// for the division. The curvature the path reports may differ from that by
        /// k_curvature_error_bound_ulps more.
        ///
        /// This is `Divergent Behavior 3`: the Kunz & Stilman paper uses no bounds on blend curvature.
        ///
        /// @param curvature Minimum acceptable blend curvature (1/radius)
        /// @return Reference to this for method chaining
        ///
        options& set_min_blend_curvature(double curvature);

        ///
        /// Sets maximum blend curvature.
        ///
        /// Waypoints whose blend arc would exceed this curvature (1/radius) are treated
        /// as unblended corners. This prevents near-degenerate tiny arcs at near-reversal
        /// waypoints. An arc that is emitted can exceed this curvature by the refit described
        /// for set_min_blend_curvature().
        ///
        /// This is `Divergent Behavior 3`: the Kunz & Stilman paper uses no bounds on blend curvature.
        ///
        /// @param curvature Maximum acceptable blend curvature (1/radius)
        /// @return Reference to this for method chaining
        ///
        options& set_max_blend_curvature(double curvature);

        ///
        /// Gets maximum blend deviation.
        ///
        /// @return Maximum distance blend arc can deviate from corner
        ///
        double max_blend_deviation() const noexcept;

        ///
        /// Gets maximum linear deviation.
        ///
        /// @return Maximum deviation for waypoint coalescing
        ///
        double max_linear_deviation() const noexcept;

        ///
        /// Gets minimum blend curvature.
        ///
        /// @return Minimum acceptable blend curvature (1/radius)
        ///
        double min_blend_curvature() const noexcept;

        ///
        /// Gets maximum blend curvature.
        ///
        /// @return Maximum acceptable blend curvature (1/radius)
        ///
        double max_blend_curvature() const noexcept;

       private:
        double max_blend_deviation_;
        double max_linear_deviation_;
        double min_blend_curvature_;
        double max_blend_curvature_;
    };

    ///
    /// Creates a path from a waypoints accumulator.
    ///
    /// Consecutive waypoints must be distinct. A zero-length leg between two has no direction,
    /// and the path refuses it rather than guess one; deduplicate before calling.
    ///
    /// @param waypoints Waypoint sequence to follow
    /// @param opts Path creation options (coalescing and blending parameters)
    /// @return Constructed path with segments
    /// @throws std::invalid_argument if there are fewer than two waypoints, if two consecutive
    /// waypoints coincide, or if the options are out of range
    ///
    [[nodiscard]] static path create(const waypoint_accumulator& waypoints, const options& opts = options{});

    ///
    /// Creates path directly from anything a waypoint accumulator will accept.
    ///
    /// @param waypoints Waypoint set, 2D and densely stored, of any rank-2 array type
    /// @param opts Path creation options (coalescing and blending parameters)
    /// @return Constructed path with segments
    /// @throws std::invalid_argument if the rank is only known at runtime and is not 2
    ///
    /// What counts as a waypoint set is the accumulator's rule, so this widens and narrows with
    /// it. Constrained, because an unconstrained template would claim everything and then fail
    /// to compile on use.
    ///
    /// A temporary is safe to pass even though the accumulator refuses one: the parameter is an
    /// lvalue by the time the accumulator sees it, and a path copies the geometry it keeps.
    ///
    template <typename T>
        requires std::constructible_from<waypoint_accumulator, const T&>
    [[nodiscard]] static path create(const T& waypoints, const options& opts = options{}) {
        return create(waypoint_accumulator{waypoints}, opts);
    }

    ///
    /// Gets total arc length of path.
    ///
    /// @return Total length in configuration space
    ///
    arc_length length() const noexcept;

    ///
    /// Gets number of segments.
    ///
    /// @return Number of linear and circular segments
    ///
    size_t size() const noexcept;

    ///
    /// Checks if path is empty.
    ///
    /// @return True if path has no segments
    ///
    bool empty() const noexcept;

    ///
    /// Forward iterator over segment views.
    ///
    class const_iterator;

    ///
    /// Gets begin iterator for segment views.
    ///
    /// @return Iterator to first segment
    ///
    const_iterator begin() const noexcept;

    ///
    /// Gets end iterator for segment views.
    ///
    /// @return Iterator past last segment
    ///
    const_iterator end() const noexcept;

    ///
    /// Gets const begin iterator for segment views.
    ///
    /// @return Const iterator to first segment (same as begin())
    ///
    const_iterator cbegin() const noexcept;

    ///
    /// Gets const end iterator for segment views.
    ///
    /// @return Const iterator past last segment (same as end())
    ///
    const_iterator cend() const noexcept;

    ///
    /// Gets number of degrees of freedom.
    ///
    /// @return Number of DOF
    ///
    size_t dof() const noexcept;

    ///
    /// Evaluates path at given arc length.
    ///
    /// @param s Arc length along path
    /// @return View of the segment containing s, with segment's arc length bounds
    ///
    segment::view operator()(arc_length s) const;

    ///
    /// Gets configuration at arc length.
    ///
    /// @param s Arc length along path
    /// @return Configuration vector at s
    ///
    xvector<> configuration(arc_length s) const;

    ///
    /// Gets tangent at arc length.
    ///
    /// @param s Arc length along path
    /// @return Unit tangent vector at s
    ///
    xvector<> tangent(arc_length s) const;

    ///
    /// Gets curvature at arc length.
    ///
    /// @param s Arc length along path
    /// @return Curvature vector at s
    ///
    xvector<> curvature(arc_length s) const;

    ///
    /// The direction of a cursor.
    ///
    /// Adjacent segments share the position of the boundary between them, and the direction decides
    /// which of the two a cursor at that position sees. It also decides which way a positive `seek_by`
    /// moves. A cursor of either direction can seek anywhere on the path.
    ///
    enum class cursor_direction : std::uint8_t {
        k_forward,  ///< A boundary belongs to the segment starting there; positive `seek_by` increases arc length
        k_reverse,  ///< A boundary belongs to the segment ending there; positive `seek_by` decreases arc length
    };

    ///
    /// Gets the other cursor direction.
    ///
    /// @param d A cursor direction
    /// @return The direction that is not d
    ///
    static constexpr cursor_direction opposite(cursor_direction d) noexcept {
        return (d == cursor_direction::k_forward) ? cursor_direction::k_reverse : cursor_direction::k_forward;
    }

    ///
    /// Cursor for efficient sequential traversal, with direction D.
    ///
    template <cursor_direction D>
    class basic_cursor;

    ///
    /// Cursor that sees the segment starting at a boundary, and whose positive `seek_by` increases arc
    /// length.
    ///
    using cursor = basic_cursor<cursor_direction::k_forward>;

    ///
    /// Cursor that sees the segment ending at a boundary, and whose positive `seek_by` decreases arc
    /// length.
    ///
    /// Obtained by flipping a cursor: `create_cursor(s).flip()`.
    ///
    using reverse_cursor = basic_cursor<cursor_direction::k_reverse>;

    ///
    /// Creates a cursor at specified arc length position.
    ///
    /// Cursors provide efficient sequential traversal. Each holds an iterator to the segment containing
    /// its position.
    /// Multiple cursors can exist on the same path (e.g., for forward/backward integration).
    ///
    /// @param s Starting position (default: 0, path start). Clamped to [0, length].
    /// @return Cursor positioned at s
    /// @throws std::invalid_argument if path is empty
    ///
    [[nodiscard]] cursor create_cursor(arc_length s = arc_length{0.0}) const;

   private:
    // Internal storage: segment with its starting position on the path
    struct positioned_segment {
        segment seg;
        arc_length start;
    };

    VIAM_TRAJEX_TOTG_HIDDEN path(std::vector<positioned_segment> segments, size_t dof, arc_length length);

    std::vector<positioned_segment> segments_;
    size_t dof_{0};
    arc_length length_{0.0};

    friend class const_iterator;

    template <cursor_direction>
    friend class basic_cursor;
};

///
/// Forward iterator for path segments, yielding segment::view on dereference.
///
/// Dereferencing returns segment::view by value, not by reference.
/// Each dereference constructs a new view object. This is intentional - views are
/// lightweight (reference + 2 arc_lengths) and computed on-the-fly from storage.
///
/// Usage:
/// @code
///   auto it = path.begin();
///   auto view = *it;        // Copy view by value (recommended)
///   auto& ref = *it;        // Binds to temporary - avoid!
///
///   // Multiple dereferences create distinct objects:
///   &(*it) != &(*it)        // true - different addresses
/// @endcode
///
class path::const_iterator {
   public:
    using iterator_category = std::bidirectional_iterator_tag;
    using value_type = segment::view;
    using difference_type = std::ptrdiff_t;
    using pointer = const segment::view*;
    using reference = segment::view;

    ///
    /// Default constructs singular iterator.
    ///
    const_iterator() noexcept;

    ///
    /// Dereferences to get segment view.
    ///
    /// @return Segment view for current segment
    ///
    segment::view operator*() const;

    ///
    /// Pre-increments iterator.
    ///
    /// @return Reference to this
    ///
    const_iterator& operator++() noexcept;

    ///
    /// Post-increments iterator.
    ///
    /// @return Iterator to previous position
    ///
    const_iterator operator++(int) noexcept;

    ///
    /// Pre-decrements iterator.
    ///
    /// @return Reference to this
    ///
    const_iterator& operator--() noexcept;

    ///
    /// Post-decrements iterator.
    ///
    /// @return Iterator to previous position
    ///
    const_iterator operator--(int) noexcept;

    ///
    /// Compares iterators for equality.
    ///
    /// @param other Iterator to compare with
    /// @return True if iterators point to same position
    ///
    bool operator==(const const_iterator& other) const noexcept;

   private:
    friend class path;

    VIAM_TRAJEX_TOTG_HIDDEN const_iterator(const path* p, std::vector<positioned_segment>::const_iterator it) noexcept;

    const path* path_;
    std::vector<positioned_segment>::const_iterator it_;
};

///
/// Cursor for efficient sequential traversal of a path.
///
/// Holds an arc length position and an iterator to the segment containing it. Dereferencing costs
/// nothing. A seek that stays in the same segment or moves to a neighbouring one costs one or two
/// comparisons, and only a longer seek searches the path, in O(log n).
///
/// D is the cursor's direction, and it decides two things. Adjacent segments share the position of
/// the boundary between them, and there a `cursor` sees the segment starting at the boundary while a
/// `reverse_cursor` sees the one ending there. At either end of the path there is only one segment,
/// and both see it. The direction also sets which way a positive `seek_by` moves. In every other
/// respect the two behave alike, and either can seek anywhere on the path. `flip()` gives the cursor
/// of the other direction at the same position.
///
/// A `reverse_cursor` is not a reverse iterator. `position()`, `seek()` and the geometry queries use
/// the path's own arc length and orientation in both directions, so the tangent is not negated, and
/// `flip()` lands on exactly the same position, without the off-by-one between
/// `std::reverse_iterator::base()` and its iterator.
///
/// Cursors are copyable, so a pass can take a snapshot of one and return to it later. The geometry
/// queries that return an array allocate a fresh one on every call. Code that queries geometry
/// repeatedly should fill its own storage through the span overloads, or hold the rich cursor that
/// `enrich()` returns.
///
/// Example usage:
/// @code
///   path p = path::create(waypoints);
///
///   // Forward integration
///   for (auto c = p.create_cursor(); c != c.end(); c.seek_by(arc_length{0.01})) {
///       auto config = c.configuration();
///       auto tangent = c.tangent();
///       // ... process ...
///   }
///
///   // Backward integration
///   auto c = p.create_cursor(p.length());  // Start at end
///   while (c.position() > arc_length{0.0}) {
///       auto config = c.configuration();
///       c.seek_by(arc_length{-0.01});  // negative delta
///   }
/// @endcode
///
/// @tparam D Direction of the cursor; see cursor_direction
///
template <path::cursor_direction D>
class path::basic_cursor {
   public:
    ///
    /// Gets the path being traversed.
    ///
    /// @return Reference to the path
    ///
    const class path& path() const noexcept;

    ///
    /// Gets current arc length position.
    ///
    /// @return Current position along path
    ///
    arc_length position() const noexcept;

    ///
    /// Dereferences cursor to get segment view at current position.
    ///
    /// Returns a view of the segment containing the current cursor position,
    /// including the segment's arc length bounds on the path.
    ///
    /// @pre The cursor is not at a sentinel (`*this != end()`). A cursor at a sentinel has no
    /// segment, as an end iterator has no element.
    /// @return View of segment at current position
    /// @note O(1) - the cursor holds the segment
    ///
    segment::view operator*() const;

    ///
    /// Seeks to specific arc length position (absolute positioning).
    ///
    /// Sets cursor position to target arc length. A target before the start of the path
    /// sets it to -infinity, and one beyond its length to +infinity. Both are sentinel
    /// positions, which compare equal to end(). A cursor at a sentinel can be sought back
    /// onto the path. It then sees the segment it would have seen had it never left.
    ///
    /// @param s Target arc length position
    /// @return Reference to this cursor for method chaining
    ///
    basic_cursor& seek(arc_length s) noexcept;

    ///
    /// Seeks along path by arc length delta (relative positioning).
    ///
    /// Equivalent to seek() to the position the delta reaches, with the same sentinels.
    /// A positive delta increases arc length on a forward cursor and decreases it on a reverse
    /// cursor. A negative delta does the opposite.
    ///
    /// @param delta Arc length offset
    /// @return Reference to this cursor for method chaining
    ///
    basic_cursor& seek_by(arc_length delta) noexcept;

    ///
    /// Gets configuration at current position.
    ///
    /// @return Configuration vector
    /// @throws std::out_of_range if cursor is at a sentinel position
    ///
    xvector<> configuration() const;

    ///
    /// Gets tangent at current position.
    ///
    /// @return Unit tangent vector
    /// @throws std::out_of_range if cursor is at a sentinel position
    ///
    xvector<> tangent() const;

    ///
    /// Gets curvature at current position.
    ///
    /// @return Curvature vector
    /// @throws std::out_of_range if cursor is at a sentinel position
    ///
    xvector<> curvature() const;

    ///
    /// Writes configuration at current position into caller-provided storage.
    ///
    /// @param out Destination, sized to the path's degrees of freedom
    /// @throws std::out_of_range if cursor is at a sentinel position
    /// @throws std::invalid_argument if out is not sized to the degrees of freedom
    ///
    void configuration(std::span<double> out) const;

    ///
    /// Writes tangent at current position into caller-provided storage.
    ///
    /// @param out Destination, sized to the path's degrees of freedom
    /// @throws std::out_of_range if cursor is at a sentinel position
    /// @throws std::invalid_argument if out is not sized to the degrees of freedom
    ///
    void tangent(std::span<double> out) const;

    ///
    /// Writes curvature at current position into caller-provided storage.
    ///
    /// @param out Destination, sized to the path's degrees of freedom
    /// @throws std::out_of_range if cursor is at a sentinel position
    /// @throws std::invalid_argument if out is not sized to the degrees of freedom
    ///
    void curvature(std::span<double> out) const;

    ///
    /// Cursor that owns and reuses storage for the geometry at its current position.
    ///
    class rich;

    ///
    /// Promotes a copy of this cursor to one that caches geometry.
    ///
    /// The returned cursor starts at this cursor's position with an empty cache, and this
    /// cursor is unaffected. Worth it where the same position is queried more than once, or
    /// often enough that per-call allocation matters.
    ///
    /// @return Rich cursor at this cursor's position
    ///
    [[nodiscard]] rich enrich() const;

    ///
    /// The cursor type of the opposite direction.
    ///
    using flipped = basic_cursor<opposite(D)>;

    ///
    /// Gets a cursor of the opposite direction at exactly this position.
    ///
    /// Inside a segment it sees the same segment. On a boundary it sees the segment on the other
    /// side. A cursor at a sentinel flips to one at the same sentinel. Flipping twice returns to
    /// this cursor's view.
    ///
    /// @return Cursor for the opposite direction at this position
    ///
    [[nodiscard]] flipped flip() const;

    ///
    /// Gets sentinel for end-of-path comparison.
    ///
    /// Returns a sentinel value that compares equal to cursors positioned
    /// past the end of the path. Useful for detecting when iteration should stop.
    ///
    /// @return Sentinel value for comparison
    ///
    std::default_sentinel_t end() const noexcept;

    ///
    /// Returns an iterator to the segment containing the current cursor position.
    ///
    /// By analogy with std::reverse_iterator::base(), unwraps the cursor to its
    /// underlying iterator primitive. The caller may decrement or increment the
    /// returned iterator to inspect adjacent segments without moving the cursor.
    ///
    /// If the cursor is singular (past end or before start), returns path().end() —
    /// the only singular iterator on path.
    ///
    /// @return Iterator to the segment containing the current position, or path().end() if singular
    ///
    path::const_iterator base() const noexcept;

    ///
    /// Compares cursor with end sentinel.
    ///
    /// The reversed comparison and `!=` come from C++20's rewritten comparisons.
    ///
    /// @return True if cursor is at sentinel position (past end or invalid)
    ///
    bool operator==(std::default_sentinel_t) const noexcept;

   private:
    friend class path;

    // flip() builds the other direction's cursor through its private constructor.
    template <cursor_direction>
    friend class basic_cursor;

    // Construct cursor at given position
    // @param p Path to traverse (must outlive cursor)
    // @param s Initial position
    VIAM_TRAJEX_TOTG_HIDDEN explicit basic_cursor(const class path* p, arc_length s);

    // Construct cursor at exactly `s`, which may be a sentinel, holding `containing`, the segment that
    // contains it by this direction's rule. flip() needs this, since it must not clamp the position.
    VIAM_TRAJEX_TOTG_HIDDEN basic_cursor(const class path* p, arc_length s, path::const_iterator containing) noexcept;

    // Move to the segment containing the current position. `motion` is how the current position
    // compares with the previous one.
    VIAM_TRAJEX_TOTG_HIDDEN void update_segment_(std::partial_ordering motion) noexcept;

    // Path being traversed
    const class path* path_;

    // Current position along path
    arc_length position_;

    // The segment containing the current position, by this direction's rule. At a sentinel it is the first
    // or last segment, which contain everything before or after the path. A seek back onto the path starts
    // from there.
    path::const_iterator segment_;
};

///
/// Cursor that owns and reuses storage for the geometry at its current position.
///
/// A plain cursor allocates a fresh array on every geometry query. This one allocates once and
/// refills in place, which over a trajectory is three allocations rather than a million.
///
/// **Two sets of accessors, one cache**: `tangent()` and its siblings return a copy, and
/// `tangent_ref()` and its siblings a reference, but every one of them reads the cache, so each
/// component is computed at most once per position however it is asked for. Taking the reference
/// saves the copy and is visible at the call.
///
/// **The _ref accessors go stale**. The reference stays valid, but what you read through it
/// follows the cursor. After a seek you keep seeing the old values until something asks for
/// that component again, and that something may be code elsewhere holding the same cursor. If
/// you need a value to survive the next seek, copy it.
///
/// **Relationship to path::cursor**: inherited privately, so a rich cursor cannot be handed out
/// as a plain one. Relocating through a base reference would move the position without clearing
/// the cache, leaving geometry that reads as valid but belongs to the position before last.
///
/// **Thread safety**: Not thread-safe, and less so than a plain cursor: the accessors fill
/// storage and are const, so concurrent reads of the same rich cursor race.
///
/// Copying copies the cache along with the position.
///
template <path::cursor_direction D>
class path::basic_cursor<D>::rich : private path::basic_cursor<D> {
   public:
    ///
    /// Constructs a rich cursor at the position of an existing cursor, with an empty cache.
    ///
    /// @param c Cursor whose position to adopt
    ///
    explicit rich(basic_cursor c);

    using basic_cursor::base;
    using basic_cursor::end;
    using basic_cursor::path;
    using basic_cursor::position;
    using basic_cursor::operator*;
    using basic_cursor::operator==;

    ///
    /// Gets configuration at current position, computing it if not already cached.
    ///
    /// @return Copy of the cached configuration
    /// @throws std::out_of_range if cursor is at a sentinel position
    ///
    [[nodiscard]] xvector<> configuration() const;

    ///
    /// Gets tangent at current position, computing it if not already cached.
    ///
    /// @return Copy of the cached unit tangent vector
    /// @throws std::out_of_range if cursor is at a sentinel position
    ///
    [[nodiscard]] xvector<> tangent() const;

    ///
    /// Gets curvature at current position, computing it if not already cached.
    ///
    /// @return Copy of the cached curvature vector
    /// @throws std::out_of_range if cursor is at a sentinel position
    ///
    [[nodiscard]] xvector<> curvature() const;

    ///
    /// Writes configuration at current position into caller-provided storage, computing it if
    /// not already cached.
    ///
    /// @param out Destination, sized to the path's degrees of freedom
    /// @throws std::out_of_range if cursor is at a sentinel position
    /// @throws std::invalid_argument if out is not sized to the degrees of freedom
    ///
    void configuration(std::span<double> out) const;

    ///
    /// Writes tangent at current position into caller-provided storage, computing it if not
    /// already cached.
    ///
    /// @param out Destination, sized to the path's degrees of freedom
    /// @throws std::out_of_range if cursor is at a sentinel position
    /// @throws std::invalid_argument if out is not sized to the degrees of freedom
    ///
    void tangent(std::span<double> out) const;

    ///
    /// Writes curvature at current position into caller-provided storage, computing it if not
    /// already cached.
    ///
    /// @param out Destination, sized to the path's degrees of freedom
    /// @throws std::out_of_range if cursor is at a sentinel position
    /// @throws std::invalid_argument if out is not sized to the degrees of freedom
    ///
    void curvature(std::span<double> out) const;

    ///
    /// Gets an independent plain cursor at this cursor's position.
    ///
    /// The result carries no cache and moves independently of this one.
    ///
    /// @return Copy of the underlying cursor
    ///
    [[nodiscard]] basic_cursor plain() const;

    ///
    /// The rich cursor type of the opposite direction.
    ///
    using flipped = typename basic_cursor::flipped::rich;

    ///
    /// Gets a rich cursor of the opposite direction at exactly this position.
    ///
    /// The result allocates its own storage and starts with an empty cache. For a one-off look at
    /// the other side, flip the plain cursor instead with `plain().flip()`, which allocates nothing.
    ///
    /// @return Rich cursor for the opposite direction at this position
    ///
    [[nodiscard]] flipped flip() const;

    ///
    /// Seeks to specific arc length position, discarding cached geometry unless the position is
    /// unchanged.
    ///
    /// @param s Target arc length position
    /// @return Reference to this cursor for method chaining
    ///
    rich& seek(arc_length s) noexcept;

    ///
    /// Seeks along path by arc length delta, discarding cached geometry unless the position is
    /// unchanged.
    ///
    /// @param delta Arc length offset
    /// @return Reference to this cursor for method chaining
    ///
    rich& seek_by(arc_length delta) noexcept;

    ///
    /// Gets configuration at current position, computing it if not already cached.
    ///
    /// @return Reference to storage owned by this cursor, which goes stale on the next seek
    /// @throws std::out_of_range if cursor is at a sentinel position
    ///
    const xvector<>& configuration_ref() const;

    ///
    /// Gets tangent at current position, computing it if not already cached.
    ///
    /// @return Reference to storage owned by this cursor, which goes stale on the next seek
    /// @throws std::out_of_range if cursor is at a sentinel position
    ///
    const xvector<>& tangent_ref() const;

    ///
    /// Gets curvature at current position, computing it if not already cached.
    ///
    /// @return Reference to storage owned by this cursor, which goes stale on the next seek
    /// @throws std::out_of_range if cursor is at a sentinel position
    ///
    const xvector<>& curvature_ref() const;

   private:
    // Position of each component within cached_bits_. One bitset rather than a flag apiece, so
    // that invalidation clears every component by construction.
    static constexpr std::size_t k_configuration_bit_ = 0;
    static constexpr std::size_t k_tangent_bit_ = 1;
    static constexpr std::size_t k_curvature_bit_ = 2;
    static constexpr std::size_t k_cached_bit_count_ = 3;

    // Called on any move: all three components belong to the position the cursor just left.
    VIAM_TRAJEX_TOTG_HIDDEN void invalidate_() noexcept;

    template <typename Fill>
    const xvector<>& cached_(xvector<>& storage, std::size_t bit, Fill&& fill) const;

    // Filled by const accessors, hence mutable. Never released while the cursor lives, which is
    // what lets the accessors hand back references. An optional<> would free and reallocate on
    // every invalidation.
    mutable xvector<> configuration_;
    mutable xvector<> tangent_;
    mutable xvector<> curvature_;
    mutable std::bitset<k_cached_bit_count_> cached_bits_;
};

// The cursor's members, and those of its nested rich cursor, are defined in path.cpp and
// instantiated there for each direction, so that their code stays out of this header. They take
// path's exported visibility as members of a class nested in it.
extern template class path::basic_cursor<path::cursor_direction::k_forward>;
extern template class path::basic_cursor<path::cursor_direction::k_reverse>;

///
/// Requirements shared by path::cursor and path::cursor::rich.
///
/// Every accessor here returns geometry by value, so generic code written against this concept
/// has no lifetime rule to get wrong. A rich cursor reached this way costs what a plain one
/// costs.
///
template <typename C>
concept cursor_like = requires(C& c, const C& cc, arc_length s) {
    { cc.path() } -> std::same_as<const path&>;
    { cc.position() } -> std::same_as<arc_length>;
    { *cc } -> std::same_as<path::segment::view>;
    { cc.base() } -> std::same_as<path::const_iterator>;
    { cc.end() } -> std::same_as<std::default_sentinel_t>;
    { c.seek(s) } -> std::same_as<C&>;
    { c.seek_by(s) } -> std::same_as<C&>;
    { cc.configuration() } -> std::same_as<xvector<>>;
    { cc.tangent() } -> std::same_as<xvector<>>;
    { cc.curvature() } -> std::same_as<xvector<>>;
    { cc == std::default_sentinel } -> std::same_as<bool>;
};

///
/// A cursor that additionally offers its geometry as a reference into storage it owns.
///
/// Refines cursor_like, so an overload constrained on this one wins for a rich cursor with no
/// `if constexpr` needed. It saves the allocation per query, at the price of a reference that
/// goes stale on the next seek.
///
template <typename C>
concept rich_cursor_like = cursor_like<C> && requires(const C& cc) {
    { cc.configuration_ref() } -> std::same_as<const xvector<>&>;
    { cc.tangent_ref() } -> std::same_as<const xvector<>&>;
    { cc.curvature_ref() } -> std::same_as<const xvector<>&>;
};

static_assert(cursor_like<path::cursor>);
static_assert(cursor_like<path::cursor::rich>);
static_assert(rich_cursor_like<path::cursor::rich>);
static_assert(!rich_cursor_like<path::cursor>);
static_assert(cursor_like<path::reverse_cursor>);
static_assert(cursor_like<path::reverse_cursor::rich>);
static_assert(rich_cursor_like<path::reverse_cursor::rich>);
static_assert(!rich_cursor_like<path::reverse_cursor>);
static_assert(std::same_as<path::cursor::flipped, path::reverse_cursor>);
static_assert(std::same_as<path::reverse_cursor::flipped, path::cursor>);
static_assert(std::same_as<path::cursor::rich::flipped, path::reverse_cursor::rich>);
static_assert(std::same_as<path::reverse_cursor::rich::flipped, path::cursor::rich>);

///
/// ADL-findable end sentinel for cursors.
///
/// Returns a sentinel value that can be compared with cursors to detect
/// end-of-path. This free function enables ADL and provides an alternative
/// to the member function cursor.end(). It is constrained rather than taking
/// path::cursor directly because a rich cursor does not convert to one.
///
/// @return Sentinel value for comparison
///
template <cursor_like C>
constexpr std::default_sentinel_t end(const C&) noexcept {
    return std::default_sentinel;
}

// Verify that path satisfies range concepts
static_assert(std::ranges::range<path>);
static_assert(std::ranges::sized_range<path>);
static_assert(std::ranges::bidirectional_range<path>);

}  // namespace viam::trajex::totg
