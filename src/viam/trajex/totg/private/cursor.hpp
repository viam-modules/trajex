#pragma once

#include <algorithm>
#include <cassert>
#include <compare>
#include <functional>
#include <iterator>
#include <ranges>

namespace viam::trajex::totg {

// Returns the element of a sorted range that contains a cursor's new target, starting from `current`, the
// element that contained its previous target, given how the target moved.
//
// The cursors keep their geometry or time in a sorted range, and hold the element containing their
// position. The element containing a target is the last one satisfying `pred`, which compares an element's
// key with the target and holds for that element and every element before it; the first element contains
// anything before the range, and the last anything after it. Whether `pred` compares with `<=` or `<` decides
// which element contains a target equal to a key, and that is all that distinguishes a forward cursor from a
// reverse one.
//
// `motion` is how the target compares with the previous one, and `pred` holds for more elements as the
// target grows. So a greater target leaves `current` and everything before it satisfying `pred`, and only
// what follows can have changed; a lesser one leaves everything after `current` failing it. Cursors mostly
// stay in the same element or move to the next, so we check the one side that can have changed, then the
// neighbour on that side, and search the whole range only for anything further. Staying costs one evaluation
// of `pred` and moving to a neighbour two, in either direction, and a target that did not move costs nothing.
//
// Preconditions: `r` is non-empty and partitioned by `pred` under `proj`, `current` contained the previous
// target, and `motion` is ordered.
//
// Note: This is private to the cursor implementations - not part of public API.
template <std::ranges::random_access_range R,
          typename Proj = std::identity,
          std::indirect_unary_predicate<std::projected<std::ranges::iterator_t<R>, Proj>> Pred>
constexpr std::ranges::borrowed_iterator_t<R> seek_from(
    R&& r, std::ranges::iterator_t<R> current, std::partial_ordering motion, Pred pred, Proj proj = {}) {
    assert(motion != std::partial_ordering::unordered);
    if (motion == std::partial_ordering::equivalent) {
        return current;
    }

    const auto first = std::ranges::begin(r);
    const auto last = std::ranges::end(r);
    const auto satisfies = [&](const auto& it) { return std::invoke(pred, std::invoke(proj, *it)); };

    // The target lies in the gap between `left` and `right` when `left` holds and `right` fails, with the
    // first element always holding and the end always failing. A move can only disturb the side of the gap
    // it moved toward, so each direction tests that side, shifts the gap one element if it no longer holds,
    // and tests again. The gap cannot shift past either end, since the ends always pass their test.
    auto left = current;
    auto right = std::ranges::next(current);
    const auto left_holds = [&] { return left == first || satisfies(left); };
    const auto right_fails = [&] { return right == last || !satisfies(right); };

    if (motion == std::partial_ordering::greater) {
        if (right_fails()) {
            return left;
        }
        left = right;
        ++right;
        if (right_fails()) {
            return left;
        }
    } else {
        if (left_holds()) {
            return left;
        }
        right = left;
        --left;
        if (left_holds()) {
            return left;
        }
    }

    // The target is further than a neighbour, and we know which side of the gap it is on, but we bisect the
    // whole range anyway. Bisecting only the known side saves a single probe and measured as much as 14%
    // slower in sampling on large paths. Sampling moves the cursor several elements per seek, so it lands here
    // on nearly every seek, and the targets of consecutive seeks are close together. A whole-range bisection's
    // probes depend only on the range, so for close targets they follow the same path and stay in cache. A
    // bisection bounded by the gap starts from a midpoint that moves with the gap, so its probes land on
    // lines the previous seek never touched.
    //
    // The first element holds by convention, as in `left_holds`, since it contains anything before the
    // range, so the bisection starts after it. That way the element before the partition point always
    // exists, and a target before every key, such as the start of the path for a reverse cursor, lands in
    // the first element without a case of its own.
    const auto after = std::ranges::partition_point(std::ranges::next(first), last, pred, proj);
    return std::ranges::prev(after);
}

}  // namespace viam::trajex::totg
