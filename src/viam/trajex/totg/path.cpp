#include <viam/trajex/totg/path.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <type_traits>
#include <utility>

#if __has_include(<xtensor/reducers/xnorm.hpp>)
#include <xtensor/core/xnoalias.hpp>
#include <xtensor/reducers/xnorm.hpp>
#else
#include <xtensor/xnoalias.hpp>
#include <xtensor/xnorm.hpp>
#endif

#include <viam/trajex/totg/private/cursor.hpp>
#include <viam/trajex/totg/trajectory.hpp>
#include <viam/trajex/totg/waypoint_accumulator.hpp>
#include <viam/trajex/types/angles.hpp>

namespace viam::trajex::totg {

namespace {

void require_dof(std::span<const double> out, std::size_t dof) {
    if (out.size() != dof) [[unlikely]] {
        throw std::invalid_argument{"Output span size does not match path degrees of freedom"};
    }
}

// Returns true when some representable arc length lies strictly between a and b, in either order. We
// step one value from a toward b, and if that lands short of b there is room between them. Path
// construction asks this before emitting a segment, since a segment with nowhere inside it can be
// stepped over but never advanced through.
bool has_interior(arc_length a, arc_length b) noexcept {
    const auto from = static_cast<double>(a);
    const auto to = static_cast<double>(b);
    return (from != to) && (std::nextafter(from, to) != to);
}

}  // namespace

path::options::options()
    : max_blend_deviation_(k_default_max_deviation),
      max_linear_deviation_(k_default_max_deviation),
      min_blend_curvature_(k_default_min_blend_curvature),
      max_blend_curvature_(k_default_max_blend_curvature) {}

path::options& path::options::set_max_deviation(double deviation) {
    return set_max_blend_deviation(deviation).set_max_linear_deviation(deviation);
}

path::options& path::options::set_max_blend_deviation(double deviation) {
    max_blend_deviation_ = deviation;
    return *this;
}

path::options& path::options::set_max_linear_deviation(double deviation) {
    max_linear_deviation_ = deviation;
    return *this;
}

path::options& path::options::set_max_blend_curvature(double curvature) {
    max_blend_curvature_ = curvature;
    return *this;
}

path::options& path::options::set_min_blend_curvature(double curvature) {
    min_blend_curvature_ = curvature;
    return *this;
}

double path::options::max_blend_deviation() const noexcept {
    return max_blend_deviation_;
}

double path::options::max_linear_deviation() const noexcept {
    return max_linear_deviation_;
}

double path::options::max_blend_curvature() const noexcept {
    return max_blend_curvature_;
}

double path::options::min_blend_curvature() const noexcept {
    return min_blend_curvature_;
}

path::segment::linear::linear(xrank_checked<xvector<>> start, const xrank_checked<xvector<>>& end)
    : start{std::move(start).take()}, length{0.0} {
    const auto diff = *end - this->start;
    const double norm = xt::norm_l2(diff)();

    // The only truly degenerate case is coincident endpoints (norm == 0), which would
    // make the unit direction undefined. For tiny-but-positive norms, the direction is
    // well-defined: callers constructing via start + len * unit_dir produce diff = len * dir,
    // and diff / len = dir exactly. TOTG handles short linear segments without issue.
    if (norm == 0.0) {
        throw std::invalid_argument{"Linear segment: start and end must be different"};
    }

    xt::noalias(this->unit_direction) = diff / norm;
    this->length = arc_length{norm};
}

path::segment::linear::linear(xrank_checked<xvector<>> start, xrank_checked<xvector<>> unit_direction, arc_length length)
    : start{std::move(start).take()}, unit_direction{std::move(unit_direction).take()}, length{length} {
    if (static_cast<double>(length) <= 0.0) {
        throw std::invalid_argument{"Linear segment: length must be positive"};
    }
}

path::segment::circular::circular(
    xrank_checked<xvector<>> apex, xrank_checked<xvector<>> t, xrank_checked<xvector<>> n, double radius, double angle_rads)
    : apex{std::move(apex).take()}, t{std::move(t).take()}, n{std::move(n).take()}, radius{radius}, angle_rads{angle_rads} {
    // NaN compares false against every bound below, so we reject non-finite input first.
    if (!xt::all(xt::isfinite(this->apex)) || !xt::all(xt::isfinite(this->t)) || !xt::all(xt::isfinite(this->n)) ||
        !std::isfinite(radius) || !std::isfinite(angle_rads)) {
        throw std::invalid_argument{"Circular segment: geometry must be finite"};
    }

    // A blend turns by less than pi. That is what guarantees each joint at most one extremum on the arc.
    if (radius <= 0.0 || angle_rads <= 0.0 || angle_rads >= std::numbers::pi) {
        throw std::invalid_argument{"Circular segment: radius must be positive and angle must lie in (0, pi)"};
    }

    // Normalizing rounds once per coordinate, and so does the sum of squares that checks it. The
    // residual a Gram-Schmidt step leaves in the dot product is the same size. This allows a few ULPs
    // of rounding per coordinate. It is not a tolerance on the geometry.
    constexpr std::size_t k_rounding_ulps_per_coordinate = 4;
    const auto rounding_ulps = k_rounding_ulps_per_coordinate * this->t.size();
    const auto rounding_bound = static_cast<double>(rounding_ulps) * std::numeric_limits<double>::epsilon();

    const auto t_norm = xt::norm_l2(this->t)();
    const auto n_norm = xt::norm_l2(this->n)();
    if (std::abs(t_norm - 1.0) > rounding_bound || std::abs(n_norm - 1.0) > rounding_bound) {
        throw std::invalid_argument{"Circular segment: t and n must be unit vectors"};
    }

    const auto dot_product = xt::sum(this->t * this->n)();
    if (std::abs(dot_product) > rounding_bound) {
        throw std::invalid_argument{"Circular segment: t and n must be perpendicular"};
    }
}

path::segment::segment(linear data) : data_{std::move(data)} {}

path::segment::segment(circular data) : data_{std::move(data)} {}

path::segment::view::view(const class segment& seg, arc_length start, arc_length end) noexcept : seg_{seg}, start_{start}, end_{end} {}

const path::segment& path::segment::view::segment() const noexcept {
    return seg_.get();
}

arc_length path::segment::view::start() const noexcept {
    return start_;
}

arc_length path::segment::view::end() const noexcept {
    return end_;
}

arc_length path::segment::view::length() const noexcept {
    return end_ - start_;
}

bool path::segment::view::has_interior() const noexcept {
    return ::viam::trajex::totg::has_interior(start_, end_);
}

std::size_t path::segment::view::dof_() const {
    return std::visit(
        [](const auto& seg_data) -> std::size_t {
            using T = std::decay_t<decltype(seg_data)>;

            if constexpr (std::is_same_v<T, segment::linear>) {
                return seg_data.start.shape(0);
            } else if constexpr (std::is_same_v<T, segment::circular>) {
                return seg_data.apex.shape(0);
            }
        },
        seg_.get().data_);
}

void path::segment::view::configuration(arc_length s, std::span<double> out) const {
    // `Correction 1`: Need to offset before Kunz & Stilman equation 7.
    const arc_length local_s = s - start_;

    if (local_s < arc_length{0.0} || local_s > length()) [[unlikely]] {
        throw std::out_of_range{"Arc length outside segment bounds"};
    }

    std::visit(
        [local_s, length = length(), out](const auto& seg_data) {
            using T = std::decay_t<decltype(seg_data)>;

            if constexpr (std::is_same_v<T, segment::linear>) {
                require_dof(out, seg_data.start.shape(0));

                // Linear interpolation: config = start + local_s * unit_direction
                const double distance = static_cast<double>(local_s);

                for (std::size_t i = 0; i < out.size(); ++i) {
                    out[i] = seg_data.start(i) + (distance * seg_data.unit_direction(i));
                }
            } else if constexpr (std::is_same_v<T, segment::circular>) {
                require_dof(out, seg_data.apex.shape(0));

                // This is Kunz & Stilman equation 7, measured from the apex so that theta runs over
                // [-angle / 2, angle / 2]. We take theta in proportion to the arc's span on the path
                // rather than as local_s / radius. The span is radius * angle rounded into the path's
                // arc length, and that rounding divided by a small radius would turn the exit tangent
                // away from the next segment's; in proportion to the span, both ends land exactly on
                // +-angle / 2. The 1 - cos(theta) term is written as 2 sin^2(theta / 2) to keep its
                // digits when theta is small.
                const auto theta = seg_data.angle_rads * ((local_s / length) - 0.5);
                const auto sin_half_theta = std::sin(theta / 2.0);
                const auto along_t = seg_data.radius * std::sin(theta);
                const auto along_n = seg_data.radius * 2.0 * sin_half_theta * sin_half_theta;

                for (std::size_t i = 0; i < out.size(); ++i) {
                    out[i] = seg_data.apex(i) + (along_t * seg_data.t(i)) + (along_n * seg_data.n(i));
                }
            }
        },
        seg_.get().data_);
}

void path::segment::view::tangent(arc_length s, std::span<double> out) const {
    // `Correction 1`: Need to offset before Kunz & Stilman equation 8.
    const arc_length local_s = s - start_;

    if (local_s < arc_length{0.0} || local_s > length()) [[unlikely]] {
        throw std::out_of_range{"Arc length outside segment bounds"};
    }

    std::visit(
        [local_s, length = length(), out](const auto& seg_data) {
            using T = std::decay_t<decltype(seg_data)>;

            if constexpr (std::is_same_v<T, segment::linear>) {
                require_dof(out, seg_data.start.shape(0));

                // Linear segment: constant unit tangent
                for (std::size_t i = 0; i < out.size(); ++i) {
                    out[i] = seg_data.unit_direction(i);
                }
            } else if constexpr (std::is_same_v<T, segment::circular>) {
                require_dof(out, seg_data.apex.shape(0));

                // This is Kunz & Stilman equation 8, with theta measured from the apex as in configuration().
                const auto theta = seg_data.angle_rads * ((local_s / length) - 0.5);
                const auto cos_theta = std::cos(theta);
                const auto sin_theta = std::sin(theta);

                for (std::size_t i = 0; i < out.size(); ++i) {
                    out[i] = (seg_data.t(i) * cos_theta) + (seg_data.n(i) * sin_theta);
                }
            }
        },
        seg_.get().data_);
}

void path::segment::view::curvature(arc_length s, std::span<double> out) const {
    // `Correction 1`: Need to offset before Kunz & Stilman equation 9.
    const arc_length local_s = s - start_;

    if (local_s < arc_length{0.0} || local_s > length()) [[unlikely]] {
        throw std::out_of_range{"Arc length outside segment bounds"};
    }

    std::visit(
        [local_s, length = length(), out](const auto& seg_data) {
            using T = std::decay_t<decltype(seg_data)>;

            if constexpr (std::is_same_v<T, segment::linear>) {
                require_dof(out, seg_data.start.shape(0));

                // Linear segment: zero curvature vector
                std::ranges::fill(out, 0.0);
            } else if constexpr (std::is_same_v<T, segment::circular>) {
                require_dof(out, seg_data.apex.shape(0));

                // This is Kunz & Stilman equation 9, with theta measured from the apex as in configuration().
                const auto theta = seg_data.angle_rads * ((local_s / length) - 0.5);
                const auto cos_theta = std::cos(theta);
                const auto sin_theta = std::sin(theta);
                const auto inverse_radius = 1.0 / seg_data.radius;

                for (std::size_t i = 0; i < out.size(); ++i) {
                    out[i] = inverse_radius * ((seg_data.n(i) * cos_theta) - (seg_data.t(i) * sin_theta));
                }
            }
        },
        seg_.get().data_);
}

std::optional<arc_length> path::segment::view::coordinate_extremum(std::size_t joint) const {
    return std::visit(
        [this, joint](const auto& seg_data) -> std::optional<arc_length> {
            using T = std::decay_t<decltype(seg_data)>;

            if constexpr (std::is_same_v<T, segment::linear>) {
                if (joint >= seg_data.start.shape(0)) [[unlikely]] {
                    throw std::out_of_range{"Joint index exceeds path degrees of freedom"};
                }
                return std::nullopt;
            } else if constexpr (std::is_same_v<T, segment::circular>) {
                if (joint >= seg_data.apex.shape(0)) [[unlikely]] {
                    throw std::out_of_range{"Joint index exceeds path degrees of freedom"};
                }

                // The joint's tangent component is cos(theta) t_i + sin(theta) n_i. It vanishes where
                // tan(theta) = -t_i / n_i, and within (-pi/2, pi/2) that has the one root atan(-t_i / n_i).
                // The arc turns by less than pi, so it lies inside that interval and any root on the arc
                // is this one. When n_i is zero the root sits at +-pi/2, outside the interval. If t_i is
                // zero as well, the joint doesn't move on this arc at all.
                //
                // The quotient is safe. t and n are unit vectors, so it can only overflow when n_i is
                // tiny, and atan takes an infinity to +-pi/2, where the root is.
                const auto t_i = seg_data.t(joint);
                const auto n_i = seg_data.n(joint);
                if (n_i == 0.0) {
                    return std::nullopt;
                }
                const auto theta = std::atan(-t_i / n_i);

                // We report the root wherever it falls, on the arc or beyond its end on the circle.
                // Whether a root just off the arc should count is the caller's decision, and it needs
                // to know how far off the root is to make it.
                return start_ + (length() * ((theta / seg_data.angle_rads) + 0.5));
            }
        },
        seg_.get().data_);
}

arc_length path::segment::view::nearest(std::span<const double> configuration) const {
    return std::visit(
        [this, configuration](const auto& seg_data) -> arc_length {
            using T = std::decay_t<decltype(seg_data)>;

            if constexpr (std::is_same_v<T, segment::linear>) {
                require_dof(configuration, seg_data.start.shape(0));

                // Project onto the line, and clamp to the segment.
                double along = 0.0;
                for (std::size_t i = 0; i < configuration.size(); ++i) {
                    along += (configuration[i] - seg_data.start(i)) * seg_data.unit_direction(i);
                }
                return std::clamp(start_ + arc_length{along}, start_, end_);
            } else if constexpr (std::is_same_v<T, segment::circular>) {
                require_dof(configuration, seg_data.apex.shape(0));

                // The arc lies on a circle about apex + radius * n. The direction from that center to
                // the configuration, within the arc's plane, gives the angle of the nearest point on
                // the circle, and because the arc turns by less than pi, clamping that angle to the arc
                // gives the nearest point on the arc. We don't form the center, which would cost about
                // radius * eps at a capped radius; the two in-plane components are taken relative to
                // the apex instead.
                double along_t = 0.0;
                double along_n = 0.0;
                for (std::size_t i = 0; i < configuration.size(); ++i) {
                    const auto offset = configuration[i] - seg_data.apex(i);
                    along_t += offset * seg_data.t(i);
                    along_n += offset * seg_data.n(i);
                }
                const auto half_angle = seg_data.angle_rads / 2.0;
                const auto theta = std::clamp(std::atan2(along_t, seg_data.radius - along_n), -half_angle, half_angle);
                return std::clamp(start_ + (length() * ((theta / seg_data.angle_rads) + 0.5)), start_, end_);
            }
        },
        seg_.get().data_);
}

xvector<> path::segment::view::configuration(arc_length s) const {
    auto result = xvector<>::from_shape(std::array<std::size_t, 1>{dof_()});
    configuration(s, std::span<double>{result.data(), result.size()});
    return result;
}

xvector<> path::segment::view::tangent(arc_length s) const {
    auto result = xvector<>::from_shape(std::array<std::size_t, 1>{dof_()});
    tangent(s, std::span<double>{result.data(), result.size()});
    return result;
}

xvector<> path::segment::view::curvature(arc_length s) const {
    auto result = xvector<>::from_shape(std::array<std::size_t, 1>{dof_()});
    curvature(s, std::span<double>{result.data(), result.size()});
    return result;
}

path::path(std::vector<positioned_segment> segments, size_t dof, arc_length length)
    : segments_{std::move(segments)}, dof_{dof}, length_{length} {}

path path::create(const waypoint_accumulator& waypoints, const options& opts) {
    if (waypoints.size() < 2) {
        throw std::invalid_argument{"Path requires at least 2 waypoints"};
    }

    if (!std::isfinite(opts.max_blend_deviation()) || opts.max_blend_deviation() < 0.0) {
        throw std::invalid_argument{"Max blend deviation must be finite and non-negative"};
    }

    if (!std::isfinite(opts.max_linear_deviation()) || opts.max_linear_deviation() < 0.0) {
        throw std::invalid_argument{"Max linear deviation must be finite and non-negative"};
    }

    if (!std::isfinite(opts.min_blend_curvature()) || opts.min_blend_curvature() <= 0.0) {
        throw std::invalid_argument{"Min blend curvature must be finite and positive"};
    }

    if (!std::isfinite(opts.max_blend_curvature()) || opts.max_blend_curvature() < 0.0) {
        throw std::invalid_argument{"Max blend curvature must be finite and non-negative"};
    }

    if (opts.max_blend_curvature() < opts.min_blend_curvature()) {
        throw std::invalid_argument{"Max blend curvature must be >= min blend curvature"};
    }

    // We build the path in two passes. Colinearization first drops waypoints that lie within a
    // tolerance tube of a straight run through their neighbours, so a nearly straight run of
    // waypoints becomes one leg. Then we walk the remaining waypoints leg by leg. At each corner
    // between two legs we either blend with a circular arc, tangent to both legs and trimming the
    // same distance from each, or leave a hard corner, and whatever a leg's blends leave of it is
    // emitted as a line. Both passes keep the path within the deviation budgets in the options.

    // This is the arc a corner would get, as raw geometry rather than a constructed segment. The loop decides
    // whether there is room for the arc on the path and only then builds the segment::circular, with
    // the radius refit to that room, so each arc is constructed and validated once, as stored.
    struct blend_geometry {
        xvector<> apex;          // Point of the arc nearest the corner
        xvector<> apex_tangent;  // Unit tangent at the apex
        xvector<> apex_normal;   // Unit normal at the apex, toward the center
        double radius;           // Natural radius, trim / tan(alpha/2), before the refit
        double angle_rads;
        double trim_distance;      // Distance trimmed from each leg at the corner
        bool takes_half_incoming;  // trim_distance is exactly half of the incoming segment
        bool takes_half_outgoing;  // trim_distance is exactly half of the outgoing segment
    };

    // A leg is the straight run from one waypoint to the next. We measure its direction and length
    // once and build everything on the leg from that one measurement. The blend at either end takes
    // the leg's direction and caps its trim at half the leg's length. The line left between the
    // blends runs along the same direction. We don't rebuild a direction from a blend's exit point,
    // because the exit point is rounded, and over the half leg or so left to the locus that rounding
    // turns the rebuilt direction by up to eps |q| over that distance.
    struct leg {
        xvector<> unit;
        double length;

        // True when the blend at the start of this leg took exactly half of it, false when the leg
        // starts at a hard waypoint.
        bool half_taken_at_start;
    };

    // A zero-length leg has no direction, and nothing built on it could have one either. We refuse
    // it here, where we can name the cause, rather than let a segment constructor reject it later.
    const auto measure_leg = [](leg& measured, const auto& from, const auto& to) {
        xt::noalias(measured.unit) = to - from;
        measured.length = xt::norm_l2(measured.unit)();
        if (measured.length == 0.0) {
            throw std::invalid_argument{"Path requires consecutive waypoints to be distinct"};
        }
        measured.unit /= measured.length;
    };

    // Try to create a circular blend arc at a corner following the algorithm from
    // Kunz & Stilman Section IV. The blend arc is tangent to both the incoming and
    // outgoing segments, trimming equal distances from each side. The blend keeps
    // the path within max_blend_deviation of the original corner waypoint.
    const auto try_create_blend = [&opts](const auto& corner, const leg& incoming, const leg& outgoing) -> std::optional<blend_geometry> {
        if (opts.max_blend_deviation() <= 0.0) {
            return std::nullopt;
        }

        // The two unit directions span a rhombus whose diagonals carry everything the blend needs. The
        // sum lies along the arc's tangent at its apex and the difference along its normal there,
        // pointing into the corner. For a turn by alpha their lengths are 2 cos(alpha/2) and
        // 2 sin(alpha/2), each good to about eps absolute.
        xvector<> apex_tangent = incoming.unit + outgoing.unit;
        xvector<> apex_normal = outgoing.unit - incoming.unit;
        const auto apex_tangent_length = xt::norm_l2(apex_tangent)();
        const auto apex_normal_length = xt::norm_l2(apex_normal)();

        // Make the diagonals an orthonormal frame. In exact arithmetic they are already perpendicular.
        // The sides are unit, so |sum|^2 + |diff|^2 = 4 and the longer diagonal is at least sqrt(2),
        // which is always well measured. The shorter is what survives a cancellation, of nearly equal
        // directions at a shallow corner or nearly opposite ones at a near reversal, and when little
        // survives its direction is mostly rounding. We trust the longer, make it unit, and keep only
        // the part of the shorter that is perpendicular to it. The rounding the shorter still carries
        // can only tilt the plane of the arc. The arc's ends feel that tilt scaled by the shorter's
        // length, which is small exactly when the tilt is large. That is why the ends meet the incoming
        // and outgoing directions to rounding at any angle.
        auto [longer, shorter] =
            (apex_normal_length > apex_tangent_length) ? std::tie(apex_normal, apex_tangent) : std::tie(apex_tangent, apex_normal);

        // With `longer` unit, `projection_length` is the signed length of the projection of `shorter` onto it.
        // The diagonals are perpendicular in exact arithmetic, so this is only the rounding in the two
        // directions.
        longer /= std::max(apex_tangent_length, apex_normal_length);
        const auto projection_length = xt::sum(shorter * longer)();

        // Scaling `longer` by that length gives the projection itself, and subtracting it is one Gram-Schmidt
        // step. What is left of `shorter` is perpendicular to `longer`, and its length tells us how far the
        // two directions are from parallel.
        xt::noalias(shorter) -= projection_length * longer;
        const auto shorter_length = xt::norm_l2(shorter)();

        // If what is left is no bigger than the rounding we just removed, the directions are parallel as far
        // as we can tell, and there is no plane to put an arc in.
        if (shorter_length <= std::abs(projection_length)) {
            return std::nullopt;
        }
        shorter /= shorter_length;

        // Kunz & Stilman equation 2 takes the angle as the arccosine of the dot product. That has no
        // digits near 0 or pi: a corner turning by 1.5e-13 reads as acos's floor of 1.5e-8 (RSDK-14911).
        // The diagonals give the angle to rounding at any size. The half and quarter angle tangents
        // fall out as ratios of the same two lengths, the quarter via
        // tan(alpha/4) = sin(alpha/2) / (1 + cos(alpha/2)). Neither length is zero, so the angle is
        // positive. It rounds to pi, which segment::circular rejects, only when the tangent diagonal is
        // below about eps of the normal one. There tan(alpha/2) is above about 1/eps, and the
        // near-reversal check below rejects that for any max_blend_curvature under 1 / (eps * trim).
        const auto angle = 2.0 * std::atan2(apex_normal_length, apex_tangent_length);
        const auto tan_half = apex_normal_length / apex_tangent_length;
        const auto tan_quarter = apex_normal_length / (2.0 + apex_tangent_length);

        // Compute trim following Kunz & Stilman equations 3-4. Three constraints apply: can't
        // trim more than half of either segment, and the deviation at the blend must stay within
        // the budget. The deviation formula inverted is: trim = deviation / tan(alpha/4). This
        // form (via the half-angle identity sin(x)/(1-cos(x)) = cot(x/2)) is well-conditioned
        // at small angles, unlike the equivalent sin(alpha/2)/(1-cos(alpha/2)) expression.
        const auto max_trim_from_segments = std::min(incoming.length / 2.0, outgoing.length / 2.0);
        const auto natural_trim = (max_trim_from_segments * tan_quarter <= opts.max_blend_deviation())
                                      ? max_trim_from_segments
                                      : opts.max_blend_deviation() / tan_quarter;

        // All curvature checks stay in trim space to avoid chains of divisions. The natural
        // radius is trim/tan(alpha/2), so:
        //   1/radius > kmax  <=>  tan(alpha/2) > kmax * trim  (near-reversal)
        //   1/radius < kmin  <=>  trim > tan(alpha/2) / kmin  (near-collinear)
        //
        // Near-reversal: emit L-L; the TOTG tangent continuity check enforces s_dot=0.
        if (tan_half > opts.max_blend_curvature() * natural_trim) {
            return std::nullopt;
        }

        // At a near-collinear corner, cap the trim at tan(alpha/2)/kmin, which puts the radius at 1/kmin
        // to within the rounding of two divisions. Between the two curvature checks the radius lies in
        // [1/kmax, 1/kmin], so dividing by tan(alpha/2) here can neither blow up nor vanish.
        const auto trim_distance = std::min(natural_trim, tan_half / opts.min_blend_curvature());
        const auto radius = trim_distance / tan_half;

        // We construct the arc from its apex rather than from its center as Kunz & Stilman equations
        // 5-6 do. The paper puts the center on the bisector, radius / cos(alpha/2) from the corner. The
        // bisector is the difference of two unit vectors, and at a shallow corner they are nearly
        // equal, so its direction has few correct digits. At the min_blend_curvature radius cap that
        // error would carry the center, and the whole arc with it, far off the path (RSDK-14911).
        // Everything about the apex is bounded by the arc's length instead.
        //
        // The apex is the point of the arc nearest the corner, at the blend's deviation from it. That
        // deviation is trim * tan(alpha/4), by the same relation the trim came from. No cosine of the
        // half angle is needed, which matters at a reversal, where it vanishes.
        xvector<> apex = corner + ((trim_distance * tan_quarter) * apex_normal);

        // Report which halves the trim took, by the same expressions that capped it. Halving is exact,
        // so these are equalities between identically computed values, not tolerances. The construction
        // loop uses them to recognize a segment that two blends consume completely.
        return blend_geometry{.apex = std::move(apex),
                              .apex_tangent = std::move(apex_tangent),
                              .apex_normal = std::move(apex_normal),
                              .radius = radius,
                              .angle_rads = angle,
                              .trim_distance = trim_distance,
                              .takes_half_incoming = (trim_distance == incoming.length / 2.0),
                              .takes_half_outgoing = (trim_distance == outgoing.length / 2.0)};
    };

    // Run colinearization as a single pass before constructing circular blends.

    auto waypoints_range = std::views::all(waypoints);
    std::optional<waypoint_accumulator> colinearized;
    if (opts.max_linear_deviation() != 0.0) {
        // The colinearity test splits into a half depending only on the segment and a half
        // depending on the locus. The loop below tests every waypoint it has skipped against
        // the same segment, so computing the first half once per segment rather than once per
        // locus removes most of the work.
        //
        // The two lambdas are not independent: `segment_deviation_context` holds state between
        // them, so `begin_segment` must run for a segment before any `locus_within_tolerance`
        // against it, and the scratch vector must not be read across a later `begin_segment`.
        struct segment_deviation_context {
            xvector<> start_to_next;
            double length_sq;
            xvector<> start_to_locus;  // Scratch for the locus test, reused across calls
        };
        segment_deviation_context segment_ctx{xvector<>::from_shape(std::array<std::size_t, 1>{waypoints.dof()}),
                                              0.0,
                                              xvector<>::from_shape(std::array<std::size_t, 1>{waypoints.dof()})};

        // Deviation is measured against a tube of this radius around the segment. Hoisted
        // because the enclosing branch has already established that the tolerance is non-zero.
        // We compare squared lengths below, so the radius is squared once here and no square root is
        // taken per locus.
        const auto radius = opts.max_linear_deviation() / 2.0;
        const auto radius_sq = radius * radius;

        // Establishes the segment that loci are tested against. Returns false when start and
        // next are the same position, because the locus is then an intentional intermediate
        // goal rather than a point along a line, and nothing may be coalesced through it.
        //
        // We compute the squared length first and let it stand in for the elementwise check on every
        // real segment, since a nonzero sum of squares can't come from a zero vector. A zero sum can,
        // or can come from components so small that their squares underflow, so only then do we check
        // the elements.
        const auto begin_segment = [&segment_ctx](const auto& start, const auto& next) -> bool {
            xt::noalias(segment_ctx.start_to_next) = next - start;
            segment_ctx.length_sq = xt::sum(segment_ctx.start_to_next * segment_ctx.start_to_next)();

            if (segment_ctx.length_sq != 0.0) {
                return true;
            }
            return !xt::all(xt::equal(segment_ctx.start_to_next, 0.0));
        };

        const auto locus_within_tolerance = [&segment_ctx, radius_sq](const auto& start, const auto& locus) -> bool {
            xt::noalias(segment_ctx.start_to_locus) = locus - start;
            const auto start_to_locus_dot_direction = xt::sum(segment_ctx.start_to_locus * segment_ctx.start_to_next)();

            // Monotonic advancement check: reject if locus would require going backward from
            // start or forward past next. This ensures we only skip waypoints that maintain
            // forward progress along the segment direction.
            //
            // We check the bounds BEFORE dividing to avoid division-by-near-zero issues.
            // Since length_sq > 0, we can multiply through the inequality:
            //   t < 0  becomes  dot < 0
            //   t > 1  becomes  dot > length_sq
            if (start_to_locus_dot_direction < 0.0 || start_to_locus_dot_direction > segment_ctx.length_sq) {
                return false;
            }

            // Now safe to divide: bounds check guarantees 0 <= t <= 1
            const auto t = start_to_locus_dot_direction / segment_ctx.length_sq;
            const auto deviation_vector = segment_ctx.start_to_locus - (t * segment_ctx.start_to_next);
            const auto deviation_sq = xt::norm_sq(deviation_vector)();

            return deviation_sq <= radius_sq;
        };

        std::vector<decltype(waypoints_range.begin())> skipped;
        for (auto base = waypoints_range.begin(); base != waypoints_range.end();) {
            if (!colinearized) {
                colinearized.emplace(*base);
            } else {
                colinearized->add_waypoint(*base);
            }

            skipped.clear();
            auto candidate = std::next(base);

            while (candidate != waypoints_range.end()) {
                auto target = std::next(candidate);
                if (target == waypoints_range.end()) {
                    break;
                }
                if (!begin_segment(*base, *target)) {
                    break;
                }
                if (!locus_within_tolerance(*base, *candidate)) {
                    break;
                }
                if (!std::ranges::all_of(skipped, [&](auto elt) { return locus_within_tolerance(*base, *elt); })) {
                    break;
                }
                skipped.push_back(candidate);
                candidate = target;
            }

            base = candidate;
        }
        waypoints_range = std::views::all(std::as_const(*colinearized));
    }

    // Each locus emits at most a line and an arc, so this bounds the segment count. Real paths fill
    // about nine tenths of it. The path keeps the slack, and in exchange no segment is ever moved to
    // grow the vector.
    std::vector<positioned_segment> segments;
    segments.reserve(2 * (std::ranges::size(waypoints_range) - 1));
    arc_length cumulative_length{0.0};

    // Track the current position on the path we're building. This must be stored as an actual
    // configuration copy (not just an iterator) because after creating a circular blend, the
    // current position becomes the blend exit point, which is a computed position between
    // waypoints rather than one of the original waypoints in the accumulator.
    xvector<> current_position = *waypoints_range.begin();

    // These are the leg into the locus and the leg out of it. Each leg is measured once, looking ahead
    // from the locus it leaves, and carried over to be the incoming leg at the locus it reaches.
    leg incoming{xvector<>::from_shape(std::array<std::size_t, 1>{waypoints.dof()}), 0.0, false};
    leg outgoing{xvector<>::from_shape(std::array<std::size_t, 1>{waypoints.dof()}), 0.0, false};
    measure_leg(outgoing, *waypoints_range.begin(), *std::next(waypoints_range.begin()));

    for (auto locus = std::next(waypoints_range.begin()); locus != waypoints_range.end(); ++locus) {
        auto next = std::next(locus);

        // The leg we measured ahead of the previous locus is the leg into this one. If there is a leg
        // beyond this locus, measure it and see whether the corner between the two gets a blend.
        std::swap(incoming, outgoing);
        std::optional<blend_geometry> blend_opt;
        if (next != waypoints_range.end()) {
            measure_leg(outgoing, *locus, *next);
            blend_opt = try_create_blend(*locus, incoming, outgoing);
        }

        // The line into the locus starts at current_position and runs along the incoming leg. Its
        // length is a scalar, so the rounding in current_position affects it only absolutely.
        const auto dist_to_locus = xt::norm_l2(*locus - current_position)();

        if (blend_opt) {
            auto& blend = *blend_opt;

            // `Divergent Behavior 5`: When adjacent blends fully consume the connecting segment,
            // the two circular arcs are emitted adjacent (C-C). The paper assumes L-C-L topology.
            //
            // Every trim is capped at half of each adjacent segment, so the only way two trims can
            // add up to the whole segment is for each to take exactly half of it. Both blends report
            // that from the comparison that set their trims, so we know the segment is gone without
            // measuring what remains. The measurement cannot be trusted to say so: the distance left
            // after the previous blend is rebuilt from its exit point, and subtracting this trim from
            // it can leave a residue of a few ULPs rather than zero, enough to survive the guard below
            // and emit a sliver that the integrator then has to stand on.
            const bool segment_fully_consumed = incoming.half_taken_at_start && blend.takes_half_incoming;

            // A segment is only worth emitting if there is somewhere to be inside it. Positions are
            // addressed in the path's own arc length, so that means a representable value strictly
            // between the endpoints. One ULP apart leaves nowhere to stand and no way to advance
            // through the segment. Two leaves exactly one position. This asks the number system rather
            // than a tolerance, so there is no epsilon in it. The length must also be positive, since
            // the distance rebuilt from the exit point can fall a few ULPs short of the trim.
            const auto incoming_line_length = dist_to_locus - blend.trim_distance;
            const bool has_incoming_line = !segment_fully_consumed && (incoming_line_length > 0.0) &&
                                           has_interior(cumulative_length, cumulative_length + arc_length{incoming_line_length});

            // The arc's span on the path is radius * angle rounded into the path's arc length. That is
            // the length it will be traversed over, and an arc needs somewhere to be inside it just as
            // a line does. A corner that turns by very little, far along the path, can have an arc
            // whose span rounds to nothing. We leave such a corner unblended, below.
            auto arc_start = cumulative_length;
            if (has_incoming_line) {
                arc_start += arc_length{incoming_line_length};
            }
            const auto arc_end = arc_start + arc_length{blend.radius * blend.angle_rads};
            if (has_interior(arc_start, arc_end)) {
                if (has_incoming_line) {
                    segments.push_back({.seg = segment{segment::linear{current_position, incoming.unit, arc_length{incoming_line_length}}},
                                        .start = cumulative_length});
                }

                // Refit the radius to the span so the arc is traversed at unit speed and still turns by
                // exactly its angle. Its ends move by about the rounding, in position only. The tangent
                // at either end depends on the angle alone.
                //
                // This is the arc's only construction, so validation happens here, after the interior
                // check. Nothing is lost by the order. The frame can only fail the constructor's checks
                // when a leg was not finite. Then the radius or the angle is NaN, the span is NaN, and
                // has_interior, whose comparisons are all true for NaN, brings us here to throw just as
                // an earlier construction would have.
                const auto span = static_cast<double>(arc_end - arc_start);
                segments.push_back({.seg = segment{segment::circular{std::move(blend.apex),
                                                                     std::move(blend.apex_tangent),
                                                                     std::move(blend.apex_normal),
                                                                     span / blend.angle_rads,
                                                                     blend.angle_rads}},
                                    .start = arc_start});
                cumulative_length = arc_end;

                // After the blend, we're positioned at the blend exit point on the outgoing segment.
                // This position doesn't correspond to any waypoint in the accumulator, which is why
                // current_position must be a configuration copy rather than an iterator.
                xt::noalias(current_position) = *locus + (blend.trim_distance * outgoing.unit);
                outgoing.half_taken_at_start = blend.takes_half_outgoing;
                continue;
            }
        }

        // There is no blend, or no room for one on the path, so we emit the line from current_position
        // to the locus and stop there. A line with no interior would repeat the next segment's start, so
        // we skip it and go straight to the locus. Skipping the last line would leave the path short of
        // its destination, so we throw instead. Deduplication should have removed a leg this short.
        const auto line_end = cumulative_length + arc_length{dist_to_locus};
        if (has_interior(cumulative_length, line_end)) {
            segments.push_back(
                {.seg = segment{segment::linear{current_position, incoming.unit, arc_length{dist_to_locus}}}, .start = cumulative_length});
            cumulative_length = line_end;
        } else if (next == waypoints_range.end()) {
            throw std::invalid_argument{"Path ends with a leg too short to traverse"};
        }

        xt::noalias(current_position) = *locus;
        outgoing.half_taken_at_start = false;
    }

    if (segments.empty()) {
        throw std::invalid_argument{"Path requires at least one non-zero length segment"};
    }

    return path{std::move(segments), waypoints.dof(), cumulative_length};
}

arc_length path::length() const noexcept {
    return length_;
}

size_t path::size() const noexcept {
    return segments_.size();
}

bool path::empty() const noexcept {
    return segments_.empty();
}

path::const_iterator path::begin() const noexcept {
    return const_iterator{this, segments_.begin()};
}

path::const_iterator path::end() const noexcept {
    return const_iterator{this, segments_.end()};
}

path::const_iterator path::cbegin() const noexcept {
    return begin();
}

path::const_iterator path::cend() const noexcept {
    return end();
}

path::const_iterator::const_iterator() noexcept : path_{nullptr} {}

path::const_iterator::const_iterator(const path* p, std::vector<positioned_segment>::const_iterator it) noexcept : path_{p}, it_{it} {}

path::segment::view path::const_iterator::operator*() const {
    // Compute end: next segment's start, or path length
    auto next = std::next(it_);
    const arc_length end = (next != path_->segments_.end()) ? next->start : path_->length_;

    return {it_->seg, it_->start, end};
}

path::const_iterator& path::const_iterator::operator++() noexcept {
    ++it_;
    return *this;
}

path::const_iterator path::const_iterator::operator++(int) noexcept {
    auto tmp = *this;
    ++(*this);
    return tmp;
}

path::const_iterator& path::const_iterator::operator--() noexcept {
    --it_;
    return *this;
}

path::const_iterator path::const_iterator::operator--(int) noexcept {
    auto tmp = *this;
    --(*this);
    return tmp;
}

bool path::const_iterator::operator==(const const_iterator& other) const noexcept {
    return it_ == other.it_;
}

size_t path::dof() const noexcept {
    return dof_;
}

path::segment::view path::operator()(arc_length s) const {
    if (segments_.empty()) [[unlikely]] {
        throw std::runtime_error{"Path has no segments"};
    }

    if (s > length_) [[unlikely]] {
        throw std::out_of_range{"Arc length exceeds path length"};
    }

    // Use binary search to find the segment containing s. We use upper_bound to find the
    // first segment that starts AFTER s, then step back one position to get the segment
    // that actually contains s. This gives O(log n) lookup for arbitrary queries.
    auto it = std::upper_bound(
        segments_.begin(), segments_.end(), s, [](arc_length value, const positioned_segment& entry) { return value < entry.start; });

    if (it == segments_.begin()) [[unlikely]] {
        throw std::runtime_error{"Arc length before path start"};
    }

    --it;

    // Calculate end position: either the start of next segment, or path length
    const arc_length segment_start = it->start;
    const arc_length segment_end = (it + 1 != segments_.end()) ? (it + 1)->start : length_;

    return {it->seg, segment_start, segment_end};
}

xvector<> path::configuration(arc_length s) const {
    return (*this)(s).configuration(s);
}

xvector<> path::tangent(arc_length s) const {
    return (*this)(s).tangent(s);
}

xvector<> path::curvature(arc_length s) const {
    return (*this)(s).curvature(s);
}

// TOOD: This clamping is sort of weird. I think it should either throw, or decay to the singular end cursor.
//
// The first segment contains the start of the path, so the cursor starts there, as if it had been at
// the start and then sought to its position.
template <path::cursor_direction D>
path::basic_cursor<D>::basic_cursor(const class path* p, arc_length s)
    : path_{p}, position_{std::clamp(s, arc_length{0.0}, p->length())}, segment_{path_->begin()} {
    if (path_->empty()) {
        throw std::invalid_argument{"Cannot create cursor for empty path"};
    }
    update_segment_(position_ <=> arc_length{0.0});
}

template <path::cursor_direction D>
path::basic_cursor<D>::basic_cursor(const class path* p, arc_length s, path::const_iterator containing) noexcept
    : path_{p}, position_{s}, segment_{containing} {}

template <path::cursor_direction D>
const path& path::basic_cursor<D>::path() const noexcept {
    return *path_;
}

template <path::cursor_direction D>
arc_length path::basic_cursor<D>::position() const noexcept {
    return position_;
}

template <path::cursor_direction D>
path::segment::view path::basic_cursor<D>::operator*() const {
    assert(*this != end());
    return *segment_;
}

template <path::cursor_direction D>
path::basic_cursor<D>& path::basic_cursor<D>::seek(arc_length s) noexcept {
    // Use +/-infinity sentinels to signal out-of-bounds positions, allowing the cursor to
    // continue operating without throwing exceptions. This is important for algorithms that
    // might overstep slightly and need to detect saturation. The sentinels are detectable
    // via comparison with end(). We park the segment on the first or last one, which contain
    // everything before or after the path. It then still contains the position, and a seek back
    // onto the path starts from it.
    if (s < arc_length{0.0}) {
        position_ = arc_length{-std::numeric_limits<double>::infinity()};
        segment_ = path_->begin();
        return *this;
    }
    if (s > path_->length()) {
        position_ = arc_length{std::numeric_limits<double>::infinity()};
        segment_ = std::prev(path_->end());
        return *this;
    }

    const auto motion = s <=> position_;
    position_ = s;
    update_segment_(motion);
    return *this;
}

template <path::cursor_direction D>
path::basic_cursor<D>& path::basic_cursor<D>::seek_by(arc_length delta) noexcept {
    if constexpr (D == cursor_direction::k_forward) {
        return seek(position_ + delta);
    } else {
        return seek(position_ - delta);
    }
}

// NOLINTNEXTLINE(readability-convert-member-functions-to-static): Must be non-static for consistent cursor API
template <path::cursor_direction D>
std::default_sentinel_t path::basic_cursor<D>::end() const noexcept {
    return std::default_sentinel;
}

template <path::cursor_direction D>
path::const_iterator path::basic_cursor<D>::base() const noexcept {
    if (*this == end()) {
        return path_->end();
    }
    return segment_;
}

template <path::cursor_direction D>
bool path::basic_cursor<D>::operator==(std::default_sentinel_t) const noexcept {
    return !std::isfinite(static_cast<double>(position_));
}

template <path::cursor_direction D>
void path::basic_cursor<D>::configuration(std::span<double> out) const {
    if (*this == end()) [[unlikely]] {
        throw std::out_of_range{"Cannot query cursor at sentinel position"};
    }

    auto view = *segment_;
    view.configuration(position_, out);
}

template <path::cursor_direction D>
void path::basic_cursor<D>::tangent(std::span<double> out) const {
    if (*this == end()) [[unlikely]] {
        throw std::out_of_range{"Cannot query cursor at sentinel position"};
    }

    auto view = *segment_;
    view.tangent(position_, out);
}

template <path::cursor_direction D>
void path::basic_cursor<D>::curvature(std::span<double> out) const {
    if (*this == end()) [[unlikely]] {
        throw std::out_of_range{"Cannot query cursor at sentinel position"};
    }

    auto view = *segment_;
    view.curvature(position_, out);
}

template <path::cursor_direction D>
xvector<> path::basic_cursor<D>::configuration() const {
    auto result = xvector<>::from_shape(std::array<std::size_t, 1>{path_->dof()});
    configuration(std::span<double>{result.data(), result.size()});
    return result;
}

template <path::cursor_direction D>
xvector<> path::basic_cursor<D>::tangent() const {
    auto result = xvector<>::from_shape(std::array<std::size_t, 1>{path_->dof()});
    tangent(std::span<double>{result.data(), result.size()});
    return result;
}

template <path::cursor_direction D>
xvector<> path::basic_cursor<D>::curvature() const {
    auto result = xvector<>::from_shape(std::array<std::size_t, 1>{path_->dof()});
    curvature(std::span<double>{result.data(), result.size()});
    return result;
}

template <path::cursor_direction D>
auto path::basic_cursor<D>::enrich() const -> rich {
    return rich{*this};
}

// The two directions disagree only exactly on a boundary, where the forward cursor sees the segment
// starting there and the reverse cursor the one ending there. Each boundary is stored once, as the next
// segment's start, so the comparison is exact. Segment starts strictly increase, so one step always
// reaches the other side. A sentinel position never equals a bound. The first and last segments have no
// neighbour to step to.
template <path::cursor_direction D>
auto path::basic_cursor<D>::flip() const -> flipped {
    auto containing = segment_;
    if constexpr (D == cursor_direction::k_forward) {
        if (containing != path_->begin() && position_ == (*containing).start()) {
            --containing;
        }
    } else {
        if (std::next(containing) != path_->end() && position_ == (*containing).end()) {
            ++containing;
        }
    }
    return flipped{path_, position_, containing};
}

template <path::cursor_direction D>
path::basic_cursor<D>::rich::rich(basic_cursor c) : basic_cursor{std::move(c)} {
    // Size all three once, here, so that no accessor ever allocates. A rich cursor on a path
    // whose dof is zero is still well-formed, and its accessors fill nothing.
    const std::array<std::size_t, 1> shape{this->path().dof()};

    configuration_ = xvector<>::from_shape(shape);
    tangent_ = xvector<>::from_shape(shape);
    curvature_ = xvector<>::from_shape(shape);
}

template <path::cursor_direction D>
path::basic_cursor<D> path::basic_cursor<D>::rich::plain() const {
    return static_cast<const basic_cursor&>(*this);
}

template <path::cursor_direction D>
auto path::basic_cursor<D>::rich::flip() const -> flipped {
    return flipped{basic_cursor::flip()};
}

template <path::cursor_direction D>
void path::basic_cursor<D>::rich::invalidate_() noexcept {
    // Assigning a fresh bitset rather than calling reset() was worth about 2% of
    // trajectory::create against libc++, where reset() at this size still went through a
    // bit-range fill. Unmeasured on other standard libraries.
    cached_bits_ = decltype(cached_bits_){};
}

// The integration loop seeks to each step's start, which is usually where the previous step's probe
// left the cursor, so a seek that does not move the cursor keeps the cache. The segment needs no
// check of its own, since the segment does not move when the position does not.
template <path::cursor_direction D>
auto path::basic_cursor<D>::rich::seek(arc_length s) noexcept -> rich& {
    const auto before = this->position();
    basic_cursor::seek(s);
    if (this->position() != before) {
        invalidate_();
    }
    return *this;
}

// The plain cursor's seek_by knows which way a delta moves in this direction, so we defer to it rather
// than restate the rule here.
template <path::cursor_direction D>
auto path::basic_cursor<D>::rich::seek_by(arc_length delta) noexcept -> rich& {
    const auto before = this->position();
    basic_cursor::seek_by(delta);
    if (this->position() != before) {
        invalidate_();
    }
    return *this;
}

// A throwing fill leaves the bit clear, so a query that failed is not later mistaken for one that
// succeeded.
template <path::cursor_direction D>
template <typename Fill>
const xvector<>& path::basic_cursor<D>::rich::cached_(xvector<>& storage, std::size_t bit, Fill&& fill) const {
    if (!cached_bits_.test(bit)) {
        std::forward<Fill>(fill)(std::span<double>{storage.data(), storage.size()});
        cached_bits_.set(bit);
    }

    return storage;
}

template <path::cursor_direction D>
const xvector<>& path::basic_cursor<D>::rich::configuration_ref() const {
    return cached_(configuration_, k_configuration_bit_, [this](std::span<double> out) { basic_cursor::configuration(out); });
}

template <path::cursor_direction D>
const xvector<>& path::basic_cursor<D>::rich::tangent_ref() const {
    return cached_(tangent_, k_tangent_bit_, [this](std::span<double> out) { basic_cursor::tangent(out); });
}

template <path::cursor_direction D>
const xvector<>& path::basic_cursor<D>::rich::curvature_ref() const {
    return cached_(curvature_, k_curvature_bit_, [this](std::span<double> out) { basic_cursor::curvature(out); });
}

template <path::cursor_direction D>
xvector<> path::basic_cursor<D>::rich::configuration() const {
    return configuration_ref();
}

template <path::cursor_direction D>
xvector<> path::basic_cursor<D>::rich::tangent() const {
    return tangent_ref();
}

template <path::cursor_direction D>
xvector<> path::basic_cursor<D>::rich::curvature() const {
    return curvature_ref();
}

template <path::cursor_direction D>
void path::basic_cursor<D>::rich::configuration(std::span<double> out) const {
    const auto& cached = configuration_ref();
    require_dof(out, cached.size());
    std::copy_n(cached.data(), cached.size(), out.data());
}

template <path::cursor_direction D>
void path::basic_cursor<D>::rich::tangent(std::span<double> out) const {
    const auto& cached = tangent_ref();
    require_dof(out, cached.size());
    std::copy_n(cached.data(), cached.size(), out.data());
}

template <path::cursor_direction D>
void path::basic_cursor<D>::rich::curvature(std::span<double> out) const {
    const auto& cached = curvature_ref();
    require_dof(out, cached.size());
    std::copy_n(cached.data(), cached.size(), out.data());
}

// The cursor's segment is the last one starting before its position. Exactly on a boundary, a forward
// cursor takes the segment starting there, so its test admits equality. A reverse cursor takes the one
// ending there, so its test is strict.
template <path::cursor_direction D>
void path::basic_cursor<D>::update_segment_(std::partial_ordering motion) noexcept {
    const auto contains_or_precedes = [s = position_](arc_length start) {
        if constexpr (D == cursor_direction::k_forward) {
            return start <= s;
        } else {
            return start < s;
        }
    };
    segment_ = const_iterator{path_, seek_from(path_->segments_, segment_.it_, motion, contains_or_precedes, &positioned_segment::start)};
}

path::cursor path::create_cursor(arc_length s) const {
    if (empty()) {
        throw std::invalid_argument{"Cannot create cursor for empty path"};
    }
    return cursor{this, s};
}

template class path::basic_cursor<path::cursor_direction::k_forward>;
template class path::basic_cursor<path::cursor_direction::k_reverse>;

}  // namespace viam::trajex::totg
