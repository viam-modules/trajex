// Tests for seek_from, the search the path and trajectory cursors share.

#include <algorithm>
#include <cmath>
#include <compare>
#include <cstddef>
#include <iterator>
#include <ranges>
#include <vector>

#include <viam/trajex/totg/private/cursor.hpp>

#include <boost/test/unit_test.hpp>

namespace {

using viam::trajex::totg::seek_from;

std::vector<double> keys_of_size(std::size_t n) {
    std::vector<double> keys(n);
    for (std::size_t i = 0; i < n; ++i) {
        keys[i] = static_cast<double>(i);
    }
    return keys;
}

// Targets on every key and between every pair of keys, and beyond both ends, so every element contains a
// target in turn and a target equal to a key exercises the strict and non-strict predicates differently.
std::vector<double> targets_for(const std::vector<double>& keys) {
    std::vector<double> targets{-1.0};
    for (const double key : keys) {
        targets.push_back(key);
        targets.push_back(key + 0.5);
    }
    return targets;
}

// The element containing the target, worked out with nothing but std::ranges::partition_point: the last
// element satisfying the predicate, or the first if none does.
template <typename Range, typename Pred>
std::ptrdiff_t oracle_index(Range&& range, Pred pred) {
    const auto after = std::ranges::partition_point(range, pred);
    const auto index = std::ranges::distance(std::ranges::begin(range), after);
    return (index == 0) ? 0 : index - 1;
}

// For every pair of targets, seeks from the element that contained the first to the second, with `motion(from,
// to)` saying how the second compares with the first in the sense seek_from expects, and checks each result
// against the oracle.
template <typename Range, typename MakePred, typename Motion>
void check_every_seek(Range&& range, const std::vector<double>& targets, MakePred make_pred, Motion motion, const char* label) {
    for (const double from : targets) {
        const auto current = std::ranges::next(std::ranges::begin(range), oracle_index(range, make_pred(from)));
        for (const double to : targets) {
            const auto result = seek_from(range, current, motion(from, to), make_pred(to));
            BOOST_TEST(std::ranges::distance(std::ranges::begin(range), result) == oracle_index(range, make_pred(to)),
                       label << " size=" << std::ranges::size(range) << " from=" << from << " to=" << to);
        }
    }
}

}  // namespace

BOOST_AUTO_TEST_SUITE(cursor_seek_from_tests)

// Ascending keys searched the way the cursors search them: `key <= target` for a forward cursor and
// `key < target` for a reverse one. Both hold for more elements as the target grows.
BOOST_AUTO_TEST_CASE(matches_the_oracle_for_every_seek_ascending) {
    const auto motion = [](double from, double to) { return to <=> from; };
    for (std::size_t n = 1; n <= 8; ++n) {
        const auto keys = keys_of_size(n);
        const auto targets = targets_for(keys);
        check_every_seek(keys, targets, [](double t) { return [t](double key) { return key <= t; }; }, motion, "ascending <=");
        check_every_seek(keys, targets, [](double t) { return [t](double key) { return key < t; }; }, motion, "ascending <");
    }
}

// The same keys through reverse iterators, descending, with the mirrored predicates, which hold for more
// elements as the target shrinks. So the motion seek_from is given is reversed too, which keeps the search
// honest about not assuming a direction of its own.
BOOST_AUTO_TEST_CASE(matches_the_oracle_for_every_seek_through_reverse_iterators) {
    const auto motion = [](double from, double to) { return from <=> to; };
    for (std::size_t n = 1; n <= 8; ++n) {
        const auto keys = keys_of_size(n);
        const auto targets = targets_for(keys);
        const auto reversed = std::views::reverse(keys);
        check_every_seek(reversed, targets, [](double t) { return [t](double key) { return key >= t; }; }, motion, "reversed >=");
        check_every_seek(reversed, targets, [](double t) { return [t](double key) { return key > t; }; }, motion, "reversed >");
    }
}

// Keys that repeat must still give the element the oracle gives.
BOOST_AUTO_TEST_CASE(matches_the_oracle_with_repeated_keys) {
    const std::vector<double> keys = {0.0, 1.0, 1.0, 1.0, 2.0, 3.0, 3.0};
    const std::vector<double> targets = {-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0};
    const auto motion = [](double from, double to) { return to <=> from; };
    check_every_seek(keys, targets, [](double t) { return [t](double key) { return key <= t; }; }, motion, "repeated <=");
    check_every_seek(keys, targets, [](double t) { return [t](double key) { return key < t; }; }, motion, "repeated <");
}

// The cursors keep structs and search them by one member, through a projection.
BOOST_AUTO_TEST_CASE(projection_selects_the_key) {
    struct entry {
        double key;
        int payload;
    };
    const std::vector<entry> entries = {{0.0, 10}, {1.0, 11}, {2.0, 12}, {3.0, 13}};
    for (auto current = entries.begin(); current != entries.end(); ++current) {
        const double from = current->key + 0.5;
        for (const double to : {-1.0, 0.0, 1.0, 1.5, 3.0, 4.0}) {
            const auto pred = [to](double key) { return key <= to; };
            const auto result = seek_from(entries, current, to <=> from, pred, &entry::key);
            BOOST_TEST(std::distance(entries.begin(), result) == oracle_index(entries, [&](const entry& e) { return pred(e.key); }),
                       "from=" << from << " to=" << to);
        }
    }
}

// A target that did not move costs nothing, staying in the same element costs one evaluation and moving to either
// neighbour two, whatever the size of the range. This is the cost the cursors rely on for small seeks.
BOOST_AUTO_TEST_CASE(nearby_seeks_cost_one_or_two_evaluations_in_either_direction) {
    const auto keys = keys_of_size(std::size_t{1} << 20);
    const auto current_index = static_cast<std::ptrdiff_t>(keys.size() / 2);
    const auto current = std::next(keys.begin(), current_index);
    const double from = static_cast<double>(current_index) + 0.5;

    struct expectation {
        double to;
        std::ptrdiff_t index;
        std::size_t evaluations;
    };
    for (const auto& [to, index, expected_evaluations] : {expectation{from, current_index, 0},
                                                          expectation{from + 0.25, current_index, 1},
                                                          expectation{from - 0.25, current_index, 1},
                                                          expectation{from + 1.0, current_index + 1, 2},
                                                          expectation{from - 1.0, current_index - 1, 2}}) {
        std::size_t evaluations = 0;
        const auto pred = [target = to, &evaluations](double key) {
            ++evaluations;
            return key <= target;
        };
        const auto result = seek_from(keys, current, to <=> from, pred);
        BOOST_TEST(std::distance(keys.begin(), result) == index, "to=" << to);
        BOOST_TEST(evaluations == expected_evaluations, "to=" << to);
    }
}

// A target further than a neighbour falls back to a bisection of the whole range: logarithmic in the range,
// never a scan.
BOOST_AUTO_TEST_CASE(long_seeks_cost_a_whole_range_bisection) {
    const auto keys = keys_of_size(1024);
    const auto current = std::next(keys.begin(), 512);
    const double from = 512.5;
    for (const double target : {10.5, 1000.5}) {
        std::size_t evaluations = 0;
        const auto pred = [target, &evaluations](double key) {
            ++evaluations;
            return key <= target;
        };
        const auto result = seek_from(keys, current, target <=> from, pred);
        BOOST_TEST(*result == std::floor(target));
        BOOST_TEST(evaluations <= 2U + 11U, "target=" << target);
    }
}

BOOST_AUTO_TEST_SUITE_END()
