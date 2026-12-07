#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <boost/test/tools/floating_point_comparison.hpp>
#include <boost/test/unit_test.hpp>

#include <viam/trajex/totg/test/criterion.hpp>
#include <viam/trajex/types/arc_length.hpp>

namespace {

using namespace viam::trajex::totg::test;
using viam::trajex::arc_length;

constexpr auto k_infinity = std::numeric_limits<double>::infinity();
constexpr auto k_nan = std::numeric_limits<double>::quiet_NaN();

// These apply each comparison's predicate at a given tolerance. A comparison's tolerance_needed() must be the
// smallest tolerance at which its predicate passes.

bool passes(const limit_comparison& c, double tolerance_percent) {
    return c.value <= c.limit * (1.0 + tolerance_percent / 100.0);
}

bool passes(const band_comparison& c, double tolerance_percent) {
    const auto magnitude = [](double bound) { return std::isinf(bound) ? 0.0 : std::abs(bound); };
    const auto margin = std::max(magnitude(c.lower), magnitude(c.upper)) * (tolerance_percent / 100.0);
    return c.value >= c.lower - margin && c.value <= c.upper + margin;
}

bool passes(const close_comparison& c, double tolerance_percent) {
    return boost::math::fpc::close_at_tolerance<double>(boost::math::fpc::percent_tolerance(tolerance_percent),
                                                        boost::math::fpc::FPC_STRONG)(c.a, c.b);
}

// A comparison's needed tolerance should be exactly what its case expects, and its predicate should pass just
// above that tolerance and fail just below it. The slack is far wider than the rounding in either
// computation and far narrower than anything a tolerance resolves.
template <typename Comparison>
void check_tolerance_needed(const Comparison& comparison, double expected_percent) {
    const auto needed = comparison.tolerance_needed();
    BOOST_TEST(needed == expected_percent, boost::test_tools::tolerance(1e-9));
    if (needed == 0.0) {
        BOOST_TEST(passes(comparison, 0.0));
        return;
    }
    BOOST_TEST(passes(comparison, needed * (1.0 + 1e-9)));
    BOOST_TEST(!passes(comparison, needed * (1.0 - 1e-9)));
}

// A limit comparison that needs exactly `percent`, for driving a criterion. The percentages the criterion
// tests use are exact in binary at limit 1.
limit_comparison needing(double percent) {
    return {.value = 1.0 + (percent / 100.0), .limit = 1.0};
}

at_point point(std::size_t index) {
    return {.index = index, .s = arc_length{static_cast<double>(index)}};
}

using point_limit_criterion = criterion<at_point, limit_comparison>;

void check_problems(const verdict& v, const std::vector<verdict::problem>& expected) {
    BOOST_TEST(v.problems == expected, boost::test_tools::per_element());
    BOOST_TEST(static_cast<bool>(v) == expected.empty());
}

tolerances relaxed(double desired, double required_percent, std::size_t expected_violations) {
    return {.desired = desired, .required = {{.percent = required_percent, .violations = expected_violations}}};
}

}  // namespace

BOOST_AUTO_TEST_SUITE(test_support_tests)

BOOST_AUTO_TEST_SUITE(tolerance_needed_tests)

BOOST_AUTO_TEST_CASE(limit) {
    check_tolerance_needed(limit_comparison{.value = 0.5, .limit = 1.0}, 0.0);
    check_tolerance_needed(limit_comparison{.value = 1.0, .limit = 1.0}, 0.0);
    check_tolerance_needed(limit_comparison{.value = -4.0, .limit = 1.0}, 0.0);
    check_tolerance_needed(limit_comparison{.value = 1.05, .limit = 1.0}, 5.0);
    check_tolerance_needed(limit_comparison{.value = 3.17, .limit = 1.0}, 217.0);
    check_tolerance_needed(limit_comparison{.value = 2.5e-3, .limit = 1e-3}, 150.0);
}

BOOST_AUTO_TEST_CASE(limit_of_zero_admits_only_zero) {
    BOOST_TEST((limit_comparison{.value = 0.0, .limit = 0.0}.tolerance_needed() == 0.0));
    BOOST_TEST((limit_comparison{.value = 1e-300, .limit = 0.0}.tolerance_needed() == k_infinity));
    BOOST_TEST(!passes(limit_comparison{.value = 1e-300, .limit = 0.0}, 1e300));
}

BOOST_AUTO_TEST_CASE(band) {
    check_tolerance_needed(band_comparison{.value = 0.0, .lower = -1.0, .upper = 1.0}, 0.0);
    check_tolerance_needed(band_comparison{.value = 1.0, .lower = -1.0, .upper = 1.0}, 0.0);
    check_tolerance_needed(band_comparison{.value = 1.5, .lower = -1.0, .upper = 1.0}, 50.0);
    check_tolerance_needed(band_comparison{.value = -3.0, .lower = -1.0, .upper = 1.0}, 200.0);

    // The band's magnitude sets the scale, whichever bound is crossed. Half a unit past either bound of [-3, 1]
    // is a sixth of 3.
    check_tolerance_needed(band_comparison{.value = 1.5, .lower = -3.0, .upper = 1.0}, 100.0 / 6.0);
    check_tolerance_needed(band_comparison{.value = -3.5, .lower = -3.0, .upper = 1.0}, 100.0 / 6.0);

    // A rounding-sized excess past a bound near zero is small against the band, not against that bound.
    check_tolerance_needed(band_comparison{.value = -2e-6, .lower = -1e-6, .upper = 0.1}, 1e-3);

    // Both bounds on one side of zero, as where the trajectory must decelerate.
    check_tolerance_needed(band_comparison{.value = -0.5, .lower = -2.0, .upper = -1.0}, 25.0);

    // A band closed to a point.
    check_tolerance_needed(band_comparison{.value = 5.5, .lower = 5.0, .upper = 5.0}, 10.0);

    // An infinite bound has no magnitude, so the finite one sets the scale.
    check_tolerance_needed(band_comparison{.value = 1.5, .lower = -k_infinity, .upper = 1.0}, 50.0);
    check_tolerance_needed(band_comparison{.value = -1.0e9, .lower = -k_infinity, .upper = 1.0}, 0.0);
}

BOOST_AUTO_TEST_CASE(band_of_zero_admits_only_zero) {
    BOOST_TEST((band_comparison{.value = 0.0, .lower = 0.0, .upper = 0.0}.tolerance_needed() == 0.0));
    BOOST_TEST((band_comparison{.value = 1e-12, .lower = 0.0, .upper = 0.0}.tolerance_needed() == k_infinity));
    BOOST_TEST(!passes(band_comparison{.value = 1e-12, .lower = 0.0, .upper = 0.0}, 1e300));
}

BOOST_AUTO_TEST_CASE(close) {
    check_tolerance_needed(close_comparison{.a = 1.0, .b = 1.0}, 0.0);

    // The strong form divides by the smaller magnitude, so operand order does not matter.
    check_tolerance_needed(close_comparison{.a = 1.0, .b = 1.01}, 1.0);
    check_tolerance_needed(close_comparison{.a = 1.01, .b = 1.0}, 1.0);

    check_tolerance_needed(close_comparison{.a = 100.0, .b = 99.0}, 100.0 / 99.0);
    check_tolerance_needed(close_comparison{.a = -2.0, .b = -2.1}, 5.0);
    check_tolerance_needed(close_comparison{.a = 1e-6, .b = 3e-6}, 200.0);
}

BOOST_AUTO_TEST_CASE(close_to_zero_admits_only_zero) {
    BOOST_TEST((close_comparison{.a = 0.0, .b = 0.0}.tolerance_needed() == 0.0));
    BOOST_TEST((close_comparison{.a = 0.0, .b = 1e-20}.tolerance_needed() == k_infinity));
    BOOST_TEST(!passes(close_comparison{.a = 0.0, .b = 1e-20}, 1e6));
}

BOOST_AUTO_TEST_CASE(close_with_an_infinite_operand_needs_infinite_tolerance) {
    // inf - inf is NaN, so two equal infinities must not slip through as NaN, which a criterion would read
    // as passing. Boost's check fails them too.
    BOOST_TEST((close_comparison{.a = k_infinity, .b = k_infinity}.tolerance_needed() == k_infinity));
    BOOST_TEST((close_comparison{.a = -k_infinity, .b = -k_infinity}.tolerance_needed() == k_infinity));
    BOOST_TEST((close_comparison{.a = k_infinity, .b = 1.0}.tolerance_needed() == k_infinity));
    BOOST_TEST(!passes(close_comparison{.a = k_infinity, .b = k_infinity}, 1e6));
}

BOOST_AUTO_TEST_CASE(nan_needs_infinite_tolerance) {
    BOOST_TEST((limit_comparison{.value = k_nan, .limit = 1.0}.tolerance_needed() == k_infinity));
    BOOST_TEST((limit_comparison{.value = 1.0, .limit = k_nan}.tolerance_needed() == k_infinity));
    BOOST_TEST((band_comparison{.value = k_nan, .lower = -1.0, .upper = 1.0}.tolerance_needed() == k_infinity));
    BOOST_TEST((band_comparison{.value = 0.0, .lower = k_nan, .upper = 1.0}.tolerance_needed() == k_infinity));
    BOOST_TEST((band_comparison{.value = 0.0, .lower = -1.0, .upper = k_nan}.tolerance_needed() == k_infinity));
    BOOST_TEST((close_comparison{.a = k_nan, .b = 1.0}.tolerance_needed() == k_infinity));
    BOOST_TEST((close_comparison{.a = 1.0, .b = k_nan}.tolerance_needed() == k_infinity));
}

BOOST_AUTO_TEST_CASE(ordered_needs_zero_or_infinite_tolerance) {
    BOOST_TEST((ordered_comparison<std::less<>>{.lhs = 1.0, .rhs = 2.0}.tolerance_needed() == 0.0));
    BOOST_TEST((ordered_comparison<std::less<>>{.lhs = 2.0, .rhs = 2.0}.tolerance_needed() == k_infinity));
    BOOST_TEST((ordered_comparison<std::less_equal<>>{.lhs = 2.0, .rhs = 2.0}.tolerance_needed() == 0.0));
    BOOST_TEST((ordered_comparison<std::greater_equal<>>{.lhs = -1e-300, .rhs = 0.0}.tolerance_needed() == k_infinity));
    BOOST_TEST((ordered_comparison<std::greater_equal<>>{.lhs = k_nan, .rhs = 0.0}.tolerance_needed() == k_infinity));

    // Ordering admits infinity; finite_comparison exists for that.
    BOOST_TEST((ordered_comparison<std::greater_equal<>>{.lhs = k_infinity, .rhs = 0.0}.tolerance_needed() == 0.0));
}

BOOST_AUTO_TEST_CASE(finite_needs_zero_or_infinite_tolerance) {
    BOOST_TEST((finite_comparison{.value = 0.0}.tolerance_needed() == 0.0));
    BOOST_TEST((finite_comparison{.value = -1e300}.tolerance_needed() == 0.0));
    BOOST_TEST((finite_comparison{.value = k_infinity}.tolerance_needed() == k_infinity));
    BOOST_TEST((finite_comparison{.value = -k_infinity}.tolerance_needed() == k_infinity));
    BOOST_TEST((finite_comparison{.value = k_nan}.tolerance_needed() == k_infinity));
}

BOOST_AUTO_TEST_SUITE_END()  // tolerance_needed_tests

BOOST_AUTO_TEST_SUITE(criterion_tests)

BOOST_AUTO_TEST_CASE(nothing_added) {
    const point_limit_criterion c{"limit", {.desired = 50.0}};
    BOOST_TEST(c.name() == "limit");
    BOOST_TEST(c.checks() == 0U);
    BOOST_TEST(c.violations() == 0U);
    BOOST_TEST(!c.first_violation().has_value());
    BOOST_TEST(!c.worst().has_value());
    BOOST_TEST(!c.evidence().worst_needed_percent.has_value());
    BOOST_TEST(c.evidence().violations == 0U);
}

BOOST_AUTO_TEST_CASE(holds_its_tolerances) {
    // Exact by default, so a check that needs any tolerance at all is a violation.
    point_limit_criterion exact{"exact"};
    BOOST_TEST(exact.tolerances().desired == 0.0);
    BOOST_TEST(!exact.tolerances().required.has_value());
    exact.add(point(0), needing(0.0));
    exact.add(point(1), needing(25.0));
    BOOST_TEST(exact.violations() == 1U);

    const point_limit_criterion relaxed{"relaxed", {.desired = 0.1, .required = {{.percent = 220.0, .violations = 14}}}};
    BOOST_TEST(relaxed.tolerances().desired == 0.1);
    BOOST_REQUIRE(relaxed.tolerances().required.has_value());
    BOOST_TEST(relaxed.tolerances().required->percent == 220.0);
    BOOST_TEST(relaxed.tolerances().required->violations == 14U);
}

BOOST_AUTO_TEST_CASE(disabled_passes_everything) {
    // No check needs more than infinite tolerance, NaN and infinite operands included, so nothing is a
    // violation and the verdict passes, though the worst check is still kept.
    point_limit_criterion c{"disabled", tolerances::disabled()};
    c.add(point(0), needing(1000.0));
    c.add(point(1), limit_comparison{.value = k_infinity, .limit = 1.0});
    c.add(point(2), limit_comparison{.value = k_nan, .limit = 1.0});
    BOOST_TEST(c.violations() == 0U);
    BOOST_TEST(!c.first_violation().has_value());
    BOOST_REQUIRE(c.worst().has_value());
    BOOST_TEST(c.worst()->where.index == 1U);
    BOOST_TEST(static_cast<bool>(c.judge()));
}

BOOST_AUTO_TEST_CASE(worst_is_kept_when_nothing_violates) {
    point_limit_criterion c{"limit", {.desired = 50.0}};
    c.add(point(0), needing(0.0));
    c.add(point(1), needing(25.0));
    c.add(point(2), needing(12.5));
    BOOST_TEST(c.violations() == 0U);
    BOOST_TEST(!c.first_violation().has_value());
    BOOST_REQUIRE(c.worst().has_value());
    BOOST_TEST(c.worst()->where.index == 1U);
}

BOOST_AUTO_TEST_CASE(counts_violations_and_keeps_the_first_violation_and_the_worst_check) {
    point_limit_criterion c{"limit", {.desired = 50.0}};
    c.add(point(0), needing(25.0));
    c.add(point(1), needing(50.0));  // exactly at the threshold passes
    c.add(point(2), needing(100.0));
    c.add(point(3), needing(300.0));
    c.add(point(4), needing(75.0));
    c.add(point(5), needing(300.0));  // a tie keeps the earlier worst
    BOOST_TEST(c.checks() == 6U);
    BOOST_TEST(c.violations() == 4U);
    BOOST_REQUIRE(c.first_violation().has_value());
    BOOST_TEST(c.first_violation()->where.index == 2U);
    BOOST_REQUIRE(c.worst().has_value());
    BOOST_TEST(c.worst()->where.index == 3U);
    BOOST_TEST(c.worst()->comparison.tolerance_needed() == 300.0);
    BOOST_TEST((c.evidence().worst_needed_percent == std::optional<double>{300.0}));
    BOOST_TEST(c.evidence().violations == 4U);
}

BOOST_AUTO_TEST_CASE(nan_is_the_worst_check) {
    point_limit_criterion c{"limit", {.desired = 50.0}};
    c.add(point(0), needing(1000.0));
    c.add(point(1), limit_comparison{.value = k_nan, .limit = 1.0});
    c.add(point(2), needing(2000.0));
    BOOST_TEST(c.violations() == 3U);
    BOOST_REQUIRE(c.worst().has_value());
    BOOST_TEST(c.worst()->where.index == 1U);
}

BOOST_AUTO_TEST_SUITE_END()  // criterion_tests

BOOST_AUTO_TEST_SUITE(verdict_tests)

BOOST_AUTO_TEST_CASE(mitigation_records_the_measurement) {
    const auto example = *verdict::mitigation_for(213.4, 14);
    BOOST_TEST(example.percent == 214.0);
    BOOST_TEST(example.violations == 14U);
    BOOST_TEST(verdict::mitigation_for(0.1008, 3)->percent == 0.101, boost::test_tools::tolerance(1e-12));
    BOOST_TEST(verdict::mitigation_for(0.37, 3)->percent == 0.37, boost::test_tools::tolerance(1e-12));
    BOOST_TEST(!verdict::mitigation_for(k_infinity, 3).has_value());
    BOOST_TEST(!verdict::mitigation_for(0.0, 0).has_value());

    // Sweep from 1e-4 to just under 1e5 in steps of 7%. Each mitigation should land less than one percent above
    // the measurement, and no further below it than the whisker taken off before rounding. It should also pass
    // its own judgement.
    for (int step = 0; step < 307; ++step) {
        const auto worst = 1e-4 * std::pow(1.07, step);
        BOOST_TEST_CONTEXT("worst=" << worst) {
            const auto m = *verdict::mitigation_for(worst, 1);
            BOOST_TEST(m.percent >= worst * (1.0 - 1e-9));
            BOOST_TEST(m.percent < worst * 1.01);
            check_problems(verdict::render({.desired = 1e-5, .required = m}, {.worst_needed_percent = worst, .violations = 1}), {});
        }
    }
}

BOOST_AUTO_TEST_CASE(without_required) {
    check_problems(verdict::render(tolerances{.desired = 0.1}, {.worst_needed_percent = 0.05, .violations = 0}), {});
    check_problems(verdict::render(tolerances{.desired = 0.1}, {.worst_needed_percent = std::nullopt, .violations = 0}), {});

    const auto beyond = verdict::render(tolerances{.desired = 0.1}, {.worst_needed_percent = 213.4, .violations = 14});
    check_problems(beyond, {verdict::k_beyond_desired});
    BOOST_REQUIRE(beyond.mitigation.has_value());
    BOOST_TEST(beyond.mitigation->percent == 214.0);
    BOOST_TEST(beyond.mitigation->violations == 14U);

    // A desired tolerance below the default is held to just the same.
    check_problems(verdict::render(tolerances{.desired = 0.001}, {.worst_needed_percent = 0.0005, .violations = 0}), {});
    check_problems(verdict::render(tolerances{.desired = 0.001}, {.worst_needed_percent = 0.002, .violations = 1}),
                   {verdict::k_beyond_desired});
}

BOOST_AUTO_TEST_CASE(required_must_be_above_desired) {
    check_problems(verdict::render(relaxed(1.0, 1.0, 3), {.worst_needed_percent = 0.5, .violations = 0}),
                   {verdict::k_required_not_above_desired});
    check_problems(verdict::render(relaxed(1.0, 0.5, 3), {.worst_needed_percent = 0.75, .violations = 3}),
                   {verdict::k_required_not_above_desired});
}

BOOST_AUTO_TEST_CASE(required_within_its_window_passes) {
    const auto v = verdict::render(relaxed(0.1, 220.0, 14), {.worst_needed_percent = 213.4, .violations = 14});
    check_problems(v, {});
    BOOST_TEST(!v.mitigation.has_value());
}

BOOST_AUTO_TEST_CASE(beyond_required_is_mitigated) {
    const auto v = verdict::render(relaxed(0.1, 220.0, 14), {.worst_needed_percent = 232.0, .violations = 14});
    check_problems(v, {verdict::k_beyond_required});
    BOOST_TEST(v.mitigation.has_value());
}

BOOST_AUTO_TEST_CASE(required_allowance_edges) {
    // Needed may rise to the regression allowance times the record, and no further.
    const auto highest = 100.0 * verdict::k_regression_allowance;
    check_problems(verdict::render(relaxed(0.1, 100.0, 10), {.worst_needed_percent = highest, .violations = 10}), {});
    check_problems(
        verdict::render(relaxed(0.1, 100.0, 10), {.worst_needed_percent = std::nextafter(highest, k_infinity), .violations = 10}),
        {verdict::k_beyond_required});

    // It may fall until the record is the improvement threshold times it, and no further.
    const auto loosest = 100.0 * verdict::k_improvement_threshold;
    check_problems(verdict::render(relaxed(0.1, loosest, 10), {.worst_needed_percent = 100.0, .violations = 10}), {});
    check_problems(
        verdict::render(relaxed(0.1, std::nextafter(loosest, k_infinity), 10), {.worst_needed_percent = 100.0, .violations = 10}),
        {verdict::k_required_too_loose});
}

BOOST_AUTO_TEST_CASE(violation_count_allowance_edges) {
    check_problems(verdict::render(relaxed(0.1, 220.0, 14), {.worst_needed_percent = 213.4, .violations = 14}), {});
    check_problems(verdict::render(relaxed(0.1, 220.0, 14), {.worst_needed_percent = 213.4, .violations = 15}), {});  // 15 <= 1.05 * 14 + 1
    check_problems(verdict::render(relaxed(0.1, 220.0, 14), {.worst_needed_percent = 213.4, .violations = 16}),
                   {verdict::k_more_violations_than_expected});
    check_problems(verdict::render(relaxed(0.1, 220.0, 14), {.worst_needed_percent = 213.4, .violations = 12}), {});  // 14 <= 1.1 * 12 + 1
    check_problems(verdict::render(relaxed(0.1, 220.0, 14), {.worst_needed_percent = 213.4, .violations = 11}),
                   {verdict::k_far_fewer_violations_than_expected});
}

BOOST_AUTO_TEST_CASE(several_problems_at_once) {
    check_problems(verdict::render(relaxed(0.1, 1000.0, 50), {.worst_needed_percent = 213.4, .violations = 14}),
                   {verdict::k_required_too_loose, verdict::k_far_fewer_violations_than_expected});
    check_problems(verdict::render(relaxed(0.1, 200.0, 10), {.worst_needed_percent = 213.4, .violations = 14}),
                   {verdict::k_beyond_required, verdict::k_more_violations_than_expected});
}

BOOST_AUTO_TEST_CASE(required_is_no_longer_needed_within_desired) {
    const auto v = verdict::render(relaxed(0.1, 220.0, 14), {.worst_needed_percent = 0.05, .violations = 0});
    check_problems(v, {verdict::k_required_no_longer_needed});
    BOOST_TEST(!v.mitigation.has_value());
    check_problems(verdict::render(relaxed(0.1, 220.0, 14), {.worst_needed_percent = std::nullopt, .violations = 0}),
                   {verdict::k_required_no_longer_needed});
}

BOOST_AUTO_TEST_CASE(required_is_kept_just_under_desired) {
    // Just under desired, within the regression allowance, a criterion keeps its required tolerance and passes.
    // Its recorded count is not held against the zero count there.
    check_problems(verdict::render(relaxed(0.1, 0.2, 14), {.worst_needed_percent = 0.098, .violations = 0}), {});
    check_problems(verdict::render(relaxed(0.1, 0.2, 14), {.worst_needed_percent = 0.09, .violations = 0}),
                   {verdict::k_required_no_longer_needed});
}

BOOST_AUTO_TEST_CASE(inconsistent_measurements_are_reported_alone) {
    check_problems(verdict::render(tolerances{.desired = 0.1}, {.worst_needed_percent = 5.0, .violations = 0}),
                   {verdict::k_inconsistent_measurement});
    check_problems(verdict::render(relaxed(0.1, 220.0, 14), {.worst_needed_percent = 0.05, .violations = 3}),
                   {verdict::k_inconsistent_measurement});
}

BOOST_AUTO_TEST_CASE(a_criterion_judges_itself) {
    point_limit_criterion c{"limit", relaxed(50.0, 260.0, 3)};
    c.add(point(0), needing(25.0));
    c.add(point(1), needing(100.0));
    c.add(point(2), needing(250.0));
    c.add(point(3), needing(75.0));
    check_problems(c.judge(), {});

    const point_limit_criterion empty{"empty"};
    check_problems(empty.judge(), {});
}

BOOST_AUTO_TEST_CASE(knows_which_way_the_change_went) {
    const auto regressed = verdict::render(relaxed(0.1, 200.0, 10), {.worst_needed_percent = 213.4, .violations = 14});
    BOOST_TEST(regressed.regressed());
    BOOST_TEST(!regressed.improved());

    const auto improved = verdict::render(relaxed(0.1, 1000.0, 50), {.worst_needed_percent = 213.4, .violations = 14});
    BOOST_TEST(improved.improved());
    BOOST_TEST(!improved.regressed());

    const auto mixed = verdict::render(relaxed(0.1, 200.0, 50), {.worst_needed_percent = 213.4, .violations = 14});
    BOOST_TEST(mixed.regressed());
    BOOST_TEST(mixed.improved());

    BOOST_TEST(verdict::render(tolerances{.desired = 0.1}, {.worst_needed_percent = 213.4, .violations = 14}).regressed());
    BOOST_TEST(verdict::render(relaxed(0.1, 220.0, 14), {.worst_needed_percent = 0.05, .violations = 0}).improved());

    // A verdict that cannot be trusted says nothing about direction.
    const auto inconsistent = verdict::render(tolerances{.desired = 0.1}, {.worst_needed_percent = 5.0, .violations = 0});
    BOOST_TEST(!inconsistent.regressed());
    BOOST_TEST(!inconsistent.improved());
}

BOOST_AUTO_TEST_CASE(failure_messages_say_which_way_the_change_went) {
    const auto says = [](const point_limit_criterion& c, std::string_view text) {
        return failure_message(c, c.judge()).find(text) != std::string::npos;
    };

    point_limit_criterion regressed{"limit", relaxed(50.0, 300.0, 1)};
    regressed.add(point(0), needing(400.0));
    BOOST_TEST(says(regressed, "This is a regression. Required 400% and 1 violations would pass, but loosening needs a reason"));

    point_limit_criterion improved{"limit", relaxed(50.0, 300.0, 3)};
    for (std::size_t i = 0; i < 3; ++i) {
        improved.add(point(i), needing(100.0));
    }
    improved.add(point(3), needing(0.0));
    BOOST_TEST(says(improved, "measured 3 violations in 4 checks"));
    BOOST_TEST(says(improved, "This is an improvement. Tighten to required 100% and 3 violations"));

    point_limit_criterion no_longer_needed{"limit", relaxed(50.0, 300.0, 3)};
    no_longer_needed.add(point(0), needing(25.0));
    BOOST_TEST(says(no_longer_needed, "This is an improvement. Remove the required tolerance"));
}

BOOST_AUTO_TEST_SUITE_END()  // verdict_tests

BOOST_AUTO_TEST_SUITE_END()  // test_support_tests
