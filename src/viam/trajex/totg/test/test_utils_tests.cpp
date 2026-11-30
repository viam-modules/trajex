#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>

#include <boost/test/tools/floating_point_comparison.hpp>
#include <boost/test/unit_test.hpp>

#include <viam/trajex/totg/test/test_utils.hpp>
#include <viam/trajex/types/arc_length.hpp>

namespace {

using namespace viam::trajex::totg::test;
using viam::trajex::arc_length;

constexpr auto k_infinity = std::numeric_limits<double>::infinity();
constexpr auto k_nan = std::numeric_limits<double>::quiet_NaN();

// The predicates the validators applied before measuring, copied from them. Each tolerance_needed must be the
// smallest tolerance at which its predicate passes.

bool passes(const limit_comparison& c, double tolerance_percent) {
    return c.value <= c.limit * (1.0 + tolerance_percent / 100.0);
}

bool passes(const band_comparison& c, double tolerance_percent) {
    const auto margin = std::max(std::abs(c.upper), std::abs(c.lower)) * (tolerance_percent / 100.0);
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
    const auto needed = tolerance_needed(comparison);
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

}  // namespace

BOOST_AUTO_TEST_SUITE(test_utils_tests)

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
    BOOST_TEST(tolerance_needed(limit_comparison{.value = 0.0, .limit = 0.0}) == 0.0);
    BOOST_TEST(tolerance_needed(limit_comparison{.value = 1e-300, .limit = 0.0}) == k_infinity);
    BOOST_TEST(!passes(limit_comparison{.value = 1e-300, .limit = 0.0}, 1e300));
}

BOOST_AUTO_TEST_CASE(band) {
    check_tolerance_needed(band_comparison{.value = 0.0, .lower = -1.0, .upper = 1.0}, 0.0);
    check_tolerance_needed(band_comparison{.value = 1.0, .lower = -1.0, .upper = 1.0}, 0.0);
    check_tolerance_needed(band_comparison{.value = 1.5, .lower = -1.0, .upper = 1.0}, 50.0);
    check_tolerance_needed(band_comparison{.value = -3.0, .lower = -1.0, .upper = 1.0}, 200.0);

    // The margin scales with the larger bound, not the one crossed: half a unit over the upper bound of
    // [-3, 1] is a sixth of 3, not half of 1.
    check_tolerance_needed(band_comparison{.value = 1.5, .lower = -3.0, .upper = 1.0}, 100.0 / 6.0);
    check_tolerance_needed(band_comparison{.value = -3.5, .lower = -3.0, .upper = 1.0}, 100.0 / 6.0);

    // Both bounds on one side of zero, as where the trajectory must decelerate.
    check_tolerance_needed(band_comparison{.value = -0.5, .lower = -2.0, .upper = -1.0}, 25.0);
}

BOOST_AUTO_TEST_CASE(band_of_zero_admits_only_zero) {
    BOOST_TEST(tolerance_needed(band_comparison{.value = 0.0, .lower = 0.0, .upper = 0.0}) == 0.0);
    BOOST_TEST(tolerance_needed(band_comparison{.value = 1e-12, .lower = 0.0, .upper = 0.0}) == k_infinity);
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
    BOOST_TEST(tolerance_needed(close_comparison{.a = 0.0, .b = 0.0}) == 0.0);
    BOOST_TEST(tolerance_needed(close_comparison{.a = 0.0, .b = 1e-20}) == k_infinity);
    BOOST_TEST(!passes(close_comparison{.a = 0.0, .b = 1e-20}, 1e6));
}

BOOST_AUTO_TEST_CASE(close_with_an_infinite_operand_needs_infinite_tolerance) {
    // inf - inf is NaN, so two equal infinities must not slip through as NaN, which a criterion would read
    // as passing. Boost's check fails them too.
    BOOST_TEST(tolerance_needed(close_comparison{.a = k_infinity, .b = k_infinity}) == k_infinity);
    BOOST_TEST(tolerance_needed(close_comparison{.a = -k_infinity, .b = -k_infinity}) == k_infinity);
    BOOST_TEST(tolerance_needed(close_comparison{.a = k_infinity, .b = 1.0}) == k_infinity);
    BOOST_TEST(!passes(close_comparison{.a = k_infinity, .b = k_infinity}, 1e6));
}

BOOST_AUTO_TEST_CASE(nan_needs_infinite_tolerance) {
    BOOST_TEST(tolerance_needed(limit_comparison{.value = k_nan, .limit = 1.0}) == k_infinity);
    BOOST_TEST(tolerance_needed(limit_comparison{.value = 1.0, .limit = k_nan}) == k_infinity);
    BOOST_TEST(tolerance_needed(band_comparison{.value = k_nan, .lower = -1.0, .upper = 1.0}) == k_infinity);
    BOOST_TEST(tolerance_needed(band_comparison{.value = 0.0, .lower = k_nan, .upper = 1.0}) == k_infinity);
    BOOST_TEST(tolerance_needed(band_comparison{.value = 0.0, .lower = -1.0, .upper = k_nan}) == k_infinity);
    BOOST_TEST(tolerance_needed(close_comparison{.a = k_nan, .b = 1.0}) == k_infinity);
    BOOST_TEST(tolerance_needed(close_comparison{.a = 1.0, .b = k_nan}) == k_infinity);
}

BOOST_AUTO_TEST_CASE(ordered_needs_zero_or_infinite_tolerance) {
    BOOST_TEST(tolerance_needed(ordered_comparison<std::less<>>{.lhs = 1.0, .rhs = 2.0}) == 0.0);
    BOOST_TEST(tolerance_needed(ordered_comparison<std::less<>>{.lhs = 2.0, .rhs = 2.0}) == k_infinity);
    BOOST_TEST(tolerance_needed(ordered_comparison<std::less_equal<>>{.lhs = 2.0, .rhs = 2.0}) == 0.0);
    BOOST_TEST(tolerance_needed(ordered_comparison<std::greater_equal<>>{.lhs = -1e-300, .rhs = 0.0}) == k_infinity);
    BOOST_TEST(tolerance_needed(ordered_comparison<std::greater_equal<>>{.lhs = k_nan, .rhs = 0.0}) == k_infinity);

    // Ordering admits infinity; finite_comparison exists for that.
    BOOST_TEST(tolerance_needed(ordered_comparison<std::greater_equal<>>{.lhs = k_infinity, .rhs = 0.0}) == 0.0);
}

BOOST_AUTO_TEST_CASE(finite_needs_zero_or_infinite_tolerance) {
    BOOST_TEST(tolerance_needed(finite_comparison{.value = 0.0}) == 0.0);
    BOOST_TEST(tolerance_needed(finite_comparison{.value = -1e300}) == 0.0);
    BOOST_TEST(tolerance_needed(finite_comparison{.value = k_infinity}) == k_infinity);
    BOOST_TEST(tolerance_needed(finite_comparison{.value = -k_infinity}) == k_infinity);
    BOOST_TEST(tolerance_needed(finite_comparison{.value = k_nan}) == k_infinity);
}

BOOST_AUTO_TEST_SUITE_END()  // tolerance_needed_tests

BOOST_AUTO_TEST_SUITE(criterion_tests)

BOOST_AUTO_TEST_CASE(nothing_added) {
    const point_limit_criterion c{"limit", {.desired = 50.0}};
    BOOST_TEST(c.name() == "limit");
    BOOST_TEST(c.violations() == 0U);
    BOOST_TEST(!c.first_violation().has_value());
    BOOST_TEST(!c.worst().has_value());
}

BOOST_AUTO_TEST_CASE(holds_its_tolerances) {
    // Exact by default: anything needing more than no tolerance at all is a violation.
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
    BOOST_TEST(c.violations() == 4U);
    BOOST_REQUIRE(c.first_violation().has_value());
    BOOST_TEST(c.first_violation()->where.index == 2U);
    BOOST_REQUIRE(c.worst().has_value());
    BOOST_TEST(c.worst()->where.index == 3U);
    BOOST_TEST(tolerance_needed(c.worst()->comparison) == 300.0);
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

BOOST_AUTO_TEST_SUITE_END()  // test_utils_tests
