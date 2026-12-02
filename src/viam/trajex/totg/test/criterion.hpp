// Checks, criteria, and the judging of criteria against tolerances, for the trajectory validators
#pragma once

#include <cmath>
#include <concepts>
#include <cstddef>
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

/// Reports a failure to the test framework as a non-fatal error. This is the one place the machinery touches
/// Boost.Test.
void report_failure(const std::string& message);

/// The failure message for a criterion whose verdict is not true: what judging found wrong, the tolerances
/// held to, what was measured, the mitigation if any, and the first violation and worst check.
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
    message << "; measured " << c.violations() << " violations";
    if (c.worst()) {
        message << ", worst needing " << c.worst()->comparison.tolerance_needed() << "%";
    }

    if (v.mitigation) {
        message << ". Mitigate with required " << v.mitigation->percent << "% and " << v.mitigation->violations << " violations";
    }

    if (c.first_violation()) {
        message << ". First violation " << *c.first_violation();
    }
    if (c.worst()) {
        message << "; worst " << *c.worst();
    }
    return message.str();
}

/// Judges each criterion and reports each one that fails, one failure apiece, so a passing run formats
/// nothing.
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
