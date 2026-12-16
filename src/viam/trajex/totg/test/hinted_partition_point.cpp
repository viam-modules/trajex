// Tests for hinted_partition_point, the search behind the path and trajectory cursors.

#include <algorithm>
#include <cstddef>
#include <functional>
#include <iterator>
#include <ranges>
#include <vector>

#include <viam/trajex/totg/private/hinted_partition_point.hpp>

#include <boost/test/unit_test.hpp>

namespace {

using viam::trajex::totg::hinted_partition_point;

std::vector<double> keys_of_size(std::size_t n) {
    std::vector<double> keys(n);
    for (std::size_t i = 0; i < n; ++i) {
        keys[i] = static_cast<double>(i);
    }
    return keys;
}

// Checks hinted_partition_point against std::ranges::partition_point for every hint position in
// `range`, including its end, for each target, with the predicate `make_pred(target)`.
template <typename Range, typename MakePred>
void check_every_hint(Range&& range, const std::vector<double>& targets, MakePred make_pred, const char* label) {
    for (const double target : targets) {
        const auto pred = make_pred(target);
        const auto expected = std::ranges::partition_point(range, pred);
        for (auto hint = std::ranges::begin(range);; ++hint) {
            const auto result = hinted_partition_point(range, hint, pred);
            BOOST_TEST(
                std::ranges::distance(std::ranges::begin(range), result) == std::ranges::distance(std::ranges::begin(range), expected),
                label << " size=" << std::ranges::size(range) << " target=" << target
                      << " h=" << std::ranges::distance(std::ranges::begin(range), hint));
            if (hint == std::ranges::end(range)) {
                break;
            }
        }
    }
}

// Targets on every key and between every pair of keys, and beyond both ends, so the partition
// point falls at every position and a target equal to a key exercises the strict and non-strict
// predicates differently.
std::vector<double> targets_for(const std::vector<double>& keys) {
    std::vector<double> targets{-1.0};
    for (const double key : keys) {
        targets.push_back(key);
        targets.push_back(key + 0.5);
    }
    return targets;
}

}  // namespace

BOOST_AUTO_TEST_SUITE(hinted_partition_point_tests)

// Ascending keys partitioned the way the cursors partition them: `key <= target` for a forward
// cursor and `key < target` for a reverse one. A target equal to a key is where they differ.
BOOST_AUTO_TEST_CASE(matches_partition_point_ascending) {
    for (std::size_t n = 0; n <= 8; ++n) {
        const auto keys = keys_of_size(n);
        const auto targets = targets_for(keys);
        check_every_hint(keys, targets, [](double t) { return [t](double key) { return key <= t; }; }, "ascending <=");
        check_every_hint(keys, targets, [](double t) { return [t](double key) { return key < t; }; }, "ascending <");
    }
}

// The same keys seen through reverse iterators, descending, with the mirrored predicates. This keeps
// the algorithm honest about not assuming a direction of its own.
BOOST_AUTO_TEST_CASE(matches_partition_point_through_reverse_iterators) {
    for (std::size_t n = 0; n <= 8; ++n) {
        const auto keys = keys_of_size(n);
        const auto targets = targets_for(keys);
        const auto reversed = std::views::reverse(keys);
        check_every_hint(reversed, targets, [](double t) { return [t](double key) { return key >= t; }; }, "reversed >=");
        check_every_hint(reversed, targets, [](double t) { return [t](double key) { return key > t; }; }, "reversed >");
    }
}

// Keys that repeat must still partition where std::ranges::partition_point says.
BOOST_AUTO_TEST_CASE(matches_partition_point_with_repeated_keys) {
    const std::vector<double> keys = {0.0, 1.0, 1.0, 1.0, 2.0, 3.0, 3.0};
    const std::vector<double> targets = {-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0};
    check_every_hint(keys, targets, [](double t) { return [t](double key) { return key <= t; }; }, "repeated <=");
    check_every_hint(keys, targets, [](double t) { return [t](double key) { return key < t; }; }, "repeated <");
}

// The cursors partition structs by one member, through a projection.
BOOST_AUTO_TEST_CASE(projection_selects_the_key) {
    struct entry {
        double key;
        int payload;
    };
    const std::vector<entry> entries = {{0.0, 10}, {1.0, 11}, {2.0, 12}, {3.0, 13}};
    for (const double target : {-1.0, 0.0, 1.0, 1.5, 3.0, 4.0}) {
        const auto pred = [target](double key) { return key <= target; };
        const auto expected = std::ranges::partition_point(entries, pred, &entry::key);
        for (auto hint = entries.begin();; ++hint) {
            const auto result = hinted_partition_point(entries, hint, pred, &entry::key);
            BOOST_TEST(std::distance(entries.begin(), result) == std::distance(entries.begin(), expected),
                       "target=" << target << " h=" << std::distance(entries.begin(), hint));
            if (hint == entries.end()) {
                break;
            }
        }
    }
}

// The cursors rely on a seek that stays at the hint, or moves to an adjacent element, costing a
// constant number of predicate evaluations whatever the size of the range: two at the hint or one
// to its right, three one to its left.
BOOST_AUTO_TEST_CASE(adjacent_answers_cost_constant_evaluations) {
    const auto keys = keys_of_size(1000);
    for (const std::size_t h : {std::size_t{2}, std::size_t{500}, std::size_t{998}}) {
        const auto hint = std::next(keys.begin(), static_cast<std::ptrdiff_t>(h));
        for (const std::ptrdiff_t offset : {-1, 0, 1}) {
            const auto answer = std::next(hint, offset);
            const double target = static_cast<double>(std::distance(keys.begin(), answer)) - 0.5;
            std::size_t evaluations = 0;
            const auto pred = [target, &evaluations](double key) {
                ++evaluations;
                return key <= target;
            };
            const auto result = hinted_partition_point(keys, hint, pred);
            BOOST_TEST(std::distance(keys.begin(), result) == std::distance(keys.begin(), answer));
            const std::size_t expected_evaluations = (offset < 0) ? 3U : 2U;
            BOOST_TEST(evaluations == expected_evaluations, "h=" << h << " offset=" << offset);
        }
    }
}

// A long jump bisects only the side of the hint the answer is on, so it costs about log2 of that
// side, never a scan.
BOOST_AUTO_TEST_CASE(long_jumps_cost_a_bisection) {
    const auto keys = keys_of_size(1024);
    const auto middle = std::next(keys.begin(), 512);
    for (const double target : {10.5, 1000.5}) {
        std::size_t evaluations = 0;
        const auto pred = [target, &evaluations](double key) {
            ++evaluations;
            return key <= target;
        };
        const auto result = hinted_partition_point(keys, middle, pred);
        BOOST_TEST(*std::prev(result) == target - 0.5);
        BOOST_TEST(evaluations <= 3U + 10U, "target=" << target);
    }
}

BOOST_AUTO_TEST_SUITE_END()
