#pragma once

#include <algorithm>
#include <compare>
#include <functional>
#include <iterator>
#include <ranges>

namespace viam::trajex::totg {

// Returns the element of a sorted range that contains a cursor's new target. `current` is the element that
// contained its previous target, and `motion` is how the new target compares with the previous one.
//
// The element containing a target is the last one satisfying `pred`, which compares an element's key with
// the target and holds for more elements as the target grows. By convention the first element also contains
// anything before the range, and the last anything after it. Whether `pred` uses `<=` or `<` decides which
// element owns a target equal to a key.
//
// A target that did not move costs nothing. Staying in the same element costs one evaluation of `pred`, and
// moving to a neighbour costs two. Anything further bisects the whole range, and so does an unordered
// `motion`, which a NaN on either side produces.
//
// Preconditions: `r` is non-empty and partitioned by `pred` under `proj`, and `current` contained the
// previous target.
//
// Note: This is private to the cursor implementations - not part of public API.
template <std::ranges::random_access_range R,
          typename Proj = std::identity,
          std::indirect_unary_predicate<std::projected<std::ranges::iterator_t<R>, Proj>> Pred>
constexpr std::ranges::borrowed_iterator_t<R> seek_from(
    R&& r, std::ranges::iterator_t<R> current, std::partial_ordering motion, Pred pred, Proj proj = {}) {
    if (motion == std::partial_ordering::equivalent) {
        return current;
    }

    const auto first = std::ranges::begin(r);
    const auto last = std::ranges::end(r);
    const auto satisfies = [&](const auto& it) { return std::invoke(pred, std::invoke(proj, *it)); };

    // Cursors mostly stay put or move to a neighbour, so we try those first. The target lies in the gap
    // between `left` and `right` when `left` holds and `right` fails. The first element always holds and
    // the end always fails. A move can only disturb the side of the gap it moved toward. We test that side,
    // and if it fails we shift the gap by one element and test again. The ends always pass, so the gap
    // never shifts past them.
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
    } else if (motion == std::partial_ordering::less) {
        if (left_holds()) {
            return left;
        }
        right = left;
        --left;
        if (left_holds()) {
            return left;
        }
    }

    // The target is further than a neighbour, or the motion is unordered and says nothing about where it
    // went. Either way we bisect the whole range, even when we know which side of the gap the target is on.
    // Sampling lands here on nearly every seek, with consecutive targets close together. A whole-range
    // bisection probes the same elements for nearby targets, so they stay in cache. A bisection bounded by
    // the gap probes elements the previous seek never touched, and measured as much as 14% slower in
    // sampling on large paths.
    //
    // The first element holds by convention, as in `left_holds`, so the bisection starts after it. The
    // partition point then always has an element before it, and a target before every key, such as the
    // start of the path for a reverse cursor, lands in the first element without a case of its own.
    const auto after = std::ranges::partition_point(std::ranges::next(first), last, pred, proj);
    return std::ranges::prev(after);
}

}  // namespace viam::trajex::totg
