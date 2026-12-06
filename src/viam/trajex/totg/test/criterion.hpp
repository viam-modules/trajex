#pragma once

#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <limits>
#include <optional>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <viam/trajex/totg/trajectory.hpp>
#include <viam/trajex/types/arc_length.hpp>

namespace viam::trajex::totg::test {

// A check is one comparison a validator makes, at one place. A criterion collects every check of one
// category over a trajectory. It counts the violations, and keeps the first violation and the worst check.

// What a check compares. Each comparison takes its form from the predicate a validator applies. Its
// tolerance_needed() is the smallest tolerance, in percent, at which it passes. That is zero when it passes
// with no tolerance, and +inf when no finite tolerance passes it, as for any excess over zero or any NaN.

/// `value <= limit * (1 + tolerance / 100)`. The phase-plane velocity check and every joint limit check.
struct limit_comparison {
    double value;
    double limit;

    double tolerance_needed() const;

    friend std::ostream& operator<<(std::ostream& os, const limit_comparison& comparison);
};

/// `value` within `[lower, upper]`, widened on both sides by the band's magnitude times `tolerance / 100`. The
/// magnitude is `max(|lower|, |upper|)` over the finite bounds. Scaling by the band rather than by the bound
/// crossed keeps a rounding-sized excess past a bound near zero from reading as a large one. The phase-plane
/// acceleration check.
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

/// An integration point. A check that judges one side of it, as at a segment boundary, also records the side.
struct at_point {
    enum side : std::uint8_t {
        k_departure,
        k_arrival,
    };

    std::size_t index;
    arc_length s;
    std::optional<enum side> side = std::nullopt;

    friend std::ostream& operator<<(std::ostream& os, const at_point& where);
};

/// The step from integration point `from` to the next.
struct across_step {
    std::size_t from;
    arc_length s_from;
    arc_length s_to;

    friend std::ostream& operator<<(std::ostream& os, const across_step& where);
};

/// One joint at an integration point, on one side of it. The path's second derivative jumps at a segment
/// boundary. A point exactly on one departs on the outgoing segment and arrives on the incoming one.
struct at_point_joint {
    enum side : std::uint8_t {
        k_departure,
        k_arrival,
    };

    std::size_t index;
    arc_length s;
    std::size_t joint;
    enum side side;

    friend std::ostream& operator<<(std::ostream& os, const at_point_joint& where);
};

/// One sample.
struct at_sample {
    trajectory::seconds t;

    friend std::ostream& operator<<(std::ostream& os, const at_sample& where);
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

    /// Returns tolerances that always pass. The desired tolerance is infinite, and no check needs more than that.
    static tolerances disabled() noexcept {
        return {.desired = std::numeric_limits<double>::infinity()};
    }

    double desired = 0.0;
    std::optional<struct required> required = std::nullopt;
};

/// The outcome of judging measurements against tolerances. It holds what judging found wrong, if anything,
/// and the required tolerance that would mitigate it. A verdict is true when nothing is wrong. Judging is
/// pure, so its rules can be tested on plain numbers. Reporting a failed verdict is a separate step.
struct verdict {
    enum problem : std::uint8_t {
        k_required_not_above_desired,
        k_beyond_desired,
        k_beyond_required,
        k_required_no_longer_needed,
        k_required_too_loose,
        k_more_violations_than_expected,
        k_far_fewer_violations_than_expected,
        k_inconsistent_measurement,
    };

    /// A required tolerance R records what a criterion measured: the tolerance its worst check needed, and how
    /// many of its checks exceeded desired. The criterion passes while `needed`, its worst check's
    /// tolerance_needed(), stays in a window around that record,
    ///
    ///     R / k_improvement_threshold <= needed <= k_regression_allowance * R
    ///
    /// and the two edges are all the allowance for drift there is. The window is a ratio, so it is the same
    /// width at every scale.
    ///
    /// The upper edge, the regression allowance, is narrow because we want to know quickly when a change makes
    /// a trajectory worse. It also has to cover drift between platforms and compilers, which is only known to be
    /// under a factor of about 1.2. Widen it if a platform starts failing criteria for nothing.
    ///
    /// The lower edge, the improvement threshold, is deliberately wider. Records are updated for improvements
    /// worth memorializing, and smaller ones pass unremarked.
    ///
    /// Violation counts are judged against the same window, widened by k_violation_slack on each side so that
    /// small counts are not fragile.
    static constexpr double k_regression_allowance = 1.05;
    static constexpr double k_improvement_threshold = 1.10;
    static constexpr double k_violation_slack = 1.0;

    /// Returns the required tolerance that records these measurements. Its percent is the needed percent rounded
    /// up to three significant figures, which moves it by less than either edge of the window. Its count is the
    /// violation count. Returns nothing when the worst check needs no finite tolerance.
    static std::optional<struct tolerances::required> mitigation_for(double worst_needed_percent, std::size_t violations);

    /// What a verdict is rendered on: the tolerance the worst check needed, absent when nothing was checked,
    /// and how many checks exceeded desired.
    struct evidence {
        std::optional<double> worst_needed_percent;
        std::size_t violations;
    };

    /// Renders the verdict on evidence held to tolerances.
    static verdict render(const tolerances& tolerances, const evidence& evidence);

    explicit operator bool() const noexcept {
        return problems.empty();
    }

    /// Returns true when some problem says the code does worse than its tolerances allow.
    bool regressed() const noexcept;

    /// Returns true when some problem says the code does better than its tolerances record.
    bool improved() const noexcept;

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
        ++checks_;
        const auto needed = comparison.tolerance_needed();
        if (needed > tolerances_.desired) {
            ++violations_;
            if (!first_violation_) {
                first_violation_.emplace(check_type{where, comparison});
            }
        }
        if (!worst_ || needed > worst_needed_) {
            worst_.emplace(check_type{where, comparison});
            worst_needed_ = needed;
        }
    }

    std::size_t checks() const noexcept {
        return checks_;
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
        return {.worst_needed_percent = worst_ ? std::optional<double>{worst_needed_} : std::nullopt, .violations = violations_};
    }

    verdict judge() const {
        return verdict::render(tolerances_, evidence());
    }

   private:
    std::string name_;
    struct tolerances tolerances_;
    std::size_t checks_ = 0;
    std::size_t violations_ = 0;
    std::optional<check_type> first_violation_;
    std::optional<check_type> worst_;
    double worst_needed_ = 0.0;
};

/// Reports a failure to the test framework as a non-fatal error. This is the one place the machinery touches
/// Boost.Test.
void report_failure(const std::string& message);

/// Returns the message reporting a criterion's failed verdict. It names the problems, the tolerances, what was
/// measured, whether that is a regression or an improvement, the mitigation if there is one, and the first
/// violation and the worst check.
template <typename Where, typename Comparison>
std::string failure_message(const criterion<Where, Comparison>& c, const verdict& v) {
    // Formatted here rather than streamed into the framework, which would print bare doubles at its own
    // precision and everything else at the stream's.
    std::ostringstream message;
    message << std::setprecision(10) << c.name() << ": ";
    for (std::size_t i = 0; i < v.problems.size(); ++i) {
        message << (i == 0 ? "" : ", ") << v.problems[i];
    }

    const auto& tolerances = c.tolerances();
    message << ". Desired " << tolerances.desired << "%";
    if (tolerances.required) {
        message << ", required " << tolerances.required->percent << "% with " << tolerances.required->violations << " violations";
    }
    message << "; measured " << c.violations() << " violations in " << c.checks() << " checks";
    if (c.worst()) {
        message << ", worst needing " << c.worst()->comparison.tolerance_needed() << "%";
    }

    // Tightening a tolerance is always safe to paste. Loosening one accepts a regression, so the message says
    // which it is rather than offering the same remedy for both.
    if (v.regressed() && v.improved()) {
        message << ". Some measurements improved and some regressed";
    } else if (v.regressed()) {
        message << ". This is a regression";
    } else if (v.improved()) {
        message << ". This is an improvement";
    }

    if (v.mitigation) {
        const auto& m = *v.mitigation;
        if (v.regressed()) {
            message << ". Required " << m.percent << "% and " << m.violations << " violations would pass, but loosening needs a reason";
        } else {
            message << ". Tighten to required " << m.percent << "% and " << m.violations << " violations";
        }
    } else if (v.improved()) {
        message << ". Remove the required tolerance";
    }

    if (c.first_violation()) {
        message << ". First violation " << *c.first_violation();
    }

    if (c.worst()) {
        message << "; worst " << *c.worst();
    }

    return message.str();
}

/// Judges each criterion and reports each one that fails. A passing run formats nothing.
template <typename... Wheres, typename... Comparisons>
void verify(const criterion<Wheres, Comparisons>&... criteria) {
    const auto verify_one = [](const auto& c) {
        if (const auto v = c.judge(); !v) {
            report_failure(failure_message(c, v));
        }
    };
    (verify_one(criteria), ...);
}

}  // namespace viam::trajex::totg::test
