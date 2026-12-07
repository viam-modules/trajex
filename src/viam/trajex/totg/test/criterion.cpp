#include <viam/trajex/totg/test/criterion.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <ostream>
#include <string>

#include <boost/test/unit_test.hpp>

namespace viam::trajex::totg::test {

namespace {

constexpr auto k_no_finite_tolerance = std::numeric_limits<double>::infinity();

}  // namespace

void report_failure(const std::string& message) {
    BOOST_ERROR(message);
}

double limit_comparison::tolerance_needed() const {
    if (std::isnan(value) || std::isnan(limit)) {
        return k_no_finite_tolerance;
    }
    if (value <= limit) {
        return 0.0;
    }
    if (!(limit > 0.0)) {
        return k_no_finite_tolerance;
    }
    return ((value / limit) - 1.0) * 100.0;
}

double band_comparison::tolerance_needed() const {
    if (std::isnan(value) || std::isnan(lower) || std::isnan(upper)) {
        return k_no_finite_tolerance;
    }
    if (value >= lower && value <= upper) {
        return 0.0;
    }
    // An infinite bound has no magnitude to scale by, so the band's magnitude is taken over its finite bounds.
    const auto magnitude = [](double bound) { return std::isinf(bound) ? 0.0 : std::abs(bound); };
    const auto scale = std::max(magnitude(lower), magnitude(upper));
    if (!(scale > 0.0)) {
        return k_no_finite_tolerance;
    }
    const auto excess = std::max(value - upper, lower - value);
    return (excess / scale) * 100.0;
}

double close_comparison::tolerance_needed() const {
    if (!std::isfinite(a) || !std::isfinite(b)) {
        return k_no_finite_tolerance;
    }
    const auto difference = std::abs(a - b);
    if (difference == 0.0) {
        return 0.0;
    }
    const auto smaller = std::min(std::abs(a), std::abs(b));
    if (!(smaller > 0.0)) {
        return k_no_finite_tolerance;
    }
    return (difference / smaller) * 100.0;
}

double finite_comparison::tolerance_needed() const {
    return std::isfinite(value) ? 0.0 : k_no_finite_tolerance;
}

std::ostream& operator<<(std::ostream& os, verdict::problem p) {
    switch (p) {
        case verdict::k_required_not_above_desired:
            return os << "required tolerance is not above desired";
        case verdict::k_beyond_desired:
            return os << "beyond desired tolerance";
        case verdict::k_beyond_required:
            return os << "beyond required tolerance";
        case verdict::k_required_no_longer_needed:
            return os << "required tolerance no longer needed";
        case verdict::k_required_too_loose:
            return os << "required tolerance too loose";
        case verdict::k_more_violations_than_expected:
            return os << "more violations than expected";
        case verdict::k_far_fewer_violations_than_expected:
            return os << "far fewer violations than expected";
        case verdict::k_inconsistent_measurement:
            return os << "worst check and violation count disagree";
    }
    return os << "unknown verdict problem";
}

bool verdict::regressed() const noexcept {
    return std::ranges::any_of(
        problems, [](problem p) { return p == k_beyond_desired || p == k_beyond_required || p == k_more_violations_than_expected; });
}

bool verdict::improved() const noexcept {
    return std::ranges::any_of(problems, [](problem p) {
        return p == k_required_no_longer_needed || p == k_required_too_loose || p == k_far_fewer_violations_than_expected;
    });
}

std::optional<struct tolerances::required> verdict::mitigation_for(double worst_needed_percent, std::size_t violations) {
    // The record is the measurement itself, since judging holds all the allowance for drift. It is rounded up,
    // less a whisker of a billionth of a step, so that a measurement already on the three-figure grid is not
    // pushed to the next step by rounding in the division. That can leave it a hair below the measurement,
    // which no window edge would ever notice.
    if (!std::isfinite(worst_needed_percent) || !(worst_needed_percent > 0.0)) {
        return std::nullopt;
    }
    const auto unit = std::pow(10.0, std::floor(std::log10(worst_needed_percent)) - 2.0);
    return {{.percent = std::ceil((worst_needed_percent / unit) - 1e-9) * unit, .violations = violations}};
}

verdict verdict::render(const tolerances& tolerances, const evidence& evidence) {
    const auto& [worst_needed_percent, violations] = evidence;
    verdict v;

    // With required at or below desired, none of the rules below mean anything.
    if (tolerances.required && !(tolerances.required->percent > tolerances.desired)) {
        v.problems.push_back(k_required_not_above_desired);
        return v;
    }

    // Being within desired and having no violations are one fact, measured two ways. If they ever disagree,
    // nothing judged from either can be trusted.
    const auto within_desired = !worst_needed_percent || *worst_needed_percent <= tolerances.desired;
    if (within_desired != (violations == 0)) {
        v.problems.push_back(k_inconsistent_measurement);
        return v;
    }

    if (!tolerances.required) {
        if (!within_desired) {
            v.problems.push_back(k_beyond_desired);
        }
    } else if (within_desired) {
        // Just under desired, the criterion would pass without its required tolerance, but a regression within
        // the allowance could take it back over. Rather than have the tolerance removed only to need it again,
        // let it pass. The violation count is zero within desired by definition, so there is nothing to judge.
        if (!worst_needed_percent || (*worst_needed_percent * k_regression_allowance) <= tolerances.desired) {
            v.problems.push_back(k_required_no_longer_needed);
        }
        return v;
    } else {
        const auto& required = *tolerances.required;
        if (*worst_needed_percent > k_regression_allowance * required.percent) {
            v.problems.push_back(k_beyond_required);
        } else if (*worst_needed_percent * k_improvement_threshold < required.percent) {
            v.problems.push_back(k_required_too_loose);
        }
        const auto actual = static_cast<double>(violations);
        const auto recorded = static_cast<double>(required.violations);
        if (actual > (k_regression_allowance * recorded) + k_violation_slack) {
            v.problems.push_back(k_more_violations_than_expected);
        } else if (recorded > (k_improvement_threshold * actual) + k_violation_slack) {
            v.problems.push_back(k_far_fewer_violations_than_expected);
        }
    }

    if (!v.problems.empty()) {
        v.mitigation = mitigation_for(*worst_needed_percent, violations);
    }
    return v;
}

std::ostream& operator<<(std::ostream& os, const limit_comparison& comparison) {
    return os << comparison.value << " against limit " << comparison.limit;
}

std::ostream& operator<<(std::ostream& os, const band_comparison& comparison) {
    return os << comparison.value << " against [" << comparison.lower << ", " << comparison.upper << "]";
}

std::ostream& operator<<(std::ostream& os, const close_comparison& comparison) {
    return os << comparison.a << " against " << comparison.b;
}

std::ostream& operator<<(std::ostream& os, const finite_comparison& comparison) {
    return os << comparison.value;
}

std::ostream& operator<<(std::ostream& os, const at_point& where) {
    if (where.side) {
        os << (*where.side == at_point::k_departure ? "departing " : "arriving at ");
    }
    return os << "integration point " << where.index << " at s=" << static_cast<double>(where.s);
}

std::ostream& operator<<(std::ostream& os, const across_step& where) {
    return os << "step " << where.from << " -> " << (where.from + 1) << " at s=" << static_cast<double>(where.s_from) << " -> "
              << static_cast<double>(where.s_to);
}

std::ostream& operator<<(std::ostream& os, const at_point_joint& where) {
    return os << "joint " << where.joint << (where.side == at_point_joint::k_departure ? " departing" : " arriving at")
              << " integration point " << where.index << " at s=" << static_cast<double>(where.s);
}

std::ostream& operator<<(std::ostream& os, const at_sample& where) {
    return os << "sample at t=" << where.t.count();
}

std::ostream& operator<<(std::ostream& os, const at_sample_joint& where) {
    return os << "joint " << where.joint << " at t=" << where.t.count();
}

std::ostream& operator<<(std::ostream& os, const across_samples_joint& where) {
    return os << "joint " << where.joint << " at t=" << where.t_from.count() << " -> " << where.t_to.count();
}

}  // namespace viam::trajex::totg::test
