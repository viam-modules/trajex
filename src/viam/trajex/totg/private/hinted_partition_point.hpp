#pragma once

#include <algorithm>
#include <functional>
#include <iterator>
#include <ranges>

namespace viam::trajex::totg {

// Returns std::ranges::partition_point(r, pred, proj), searching outward from `hint`.
//
// The cursors keep a hint near the partition point they last found, and most seeks land on it or
// one element away. The predicate evaluated at the hint says which side of it the partition point
// lies on, so the search direction comes from the data rather than from the caller: true means
// the point is strictly to the right of the hint, false means it is at the hint or to its left. We
// check the adjacent candidate on that side before bisecting the remaining half-range, so a long
// jump costs a binary search over only the side it can be on.
//
// Partition points are not symmetric about the hint. An answer at the hint or one to its right is
// confirmed by two evaluations, but one to its left needs a third, since the element before it
// must also be seen to satisfy the predicate.
//
// Preconditions: `r` is partitioned by `pred` under `proj`, and `hint` is in [begin(r), end(r)].
//
// Note: This is private to the cursor implementations - not part of public API.
template <std::ranges::random_access_range R,
          typename Proj = std::identity,
          std::indirect_unary_predicate<std::projected<std::ranges::iterator_t<R>, Proj>> Pred>
constexpr std::ranges::borrowed_iterator_t<R> hinted_partition_point(R&& r, std::ranges::iterator_t<R> hint, Pred pred, Proj proj = {}) {
    const auto first = std::ranges::begin(r);
    const auto last = std::ranges::end(r);
    const auto satisfies = [&](const auto& it) -> bool { return std::invoke(pred, std::invoke(proj, *it)); };

    if (hint != last && satisfies(hint)) {
        const auto next = std::ranges::next(hint);
        if (next == last || !satisfies(next)) {
            return next;
        }
        return std::ranges::partition_point(std::ranges::next(next), last, pred, proj);
    }

    if (hint == first) {
        return first;
    }
    const auto prev = std::ranges::prev(hint);
    if (satisfies(prev)) {
        return hint;
    }
    if (prev == first) {
        return first;
    }
    const auto prev_prev = std::ranges::prev(prev);
    if (satisfies(prev_prev)) {
        return prev;
    }
    return std::ranges::partition_point(first, prev_prev, pred, proj);
}

}  // namespace viam::trajex::totg
