import os
import sys
sys.setrecursionlimit(10000)


def solve_one(universe, masks):
    full = (1 << universe) - 1
    union = 0
    for mask in masks:
        union |= mask
    if union != full:
        return -1
    # Keep only maximal subsets: a subset of another is never better.
    masks = sorted(set(masks), key=lambda m: -m.bit_count())
    kept = []
    for mask in masks:
        if mask and not any(mask | other == other for other in kept):
            kept.append(mask)
    masks = kept
    if full in masks:
        return 1
    # Relabel elements rarest-first, so the lowest set bit of the
    # uncovered mask is always a good branching element.
    degree = [0] * universe
    for mask in masks:
        rest = mask
        while rest:
            bit = rest & -rest
            degree[bit.bit_length() - 1] += 1
            rest ^= bit
    order = sorted(range(universe), key=lambda e: degree[e])
    position = [0] * universe
    for new_index, element in enumerate(order):
        position[element] = new_index
    relabeled = []
    for mask in masks:
        new_mask = 0
        rest = mask
        while rest:
            bit = rest & -rest
            new_mask |= 1 << position[bit.bit_length() - 1]
            rest ^= bit
        relabeled.append(new_mask)
    masks = relabeled
    max_size = max(mask.bit_count() for mask in masks)

    covering = [[] for _ in range(universe)]
    for mask in masks:
        rest = mask
        while rest:
            bit = rest & -rest
            covering[bit.bit_length() - 1].append(mask)
            rest ^= bit
    # Elements co-coverable with each element (packing lower bound).
    co_cover = []
    for element in range(universe):
        joined = 0
        for mask in covering[element]:
            joined |= mask
        co_cover.append(joined)

    def packing_bound(uncovered):
        forbidden = 0
        count = 0
        rest = uncovered
        while rest:
            bit = rest & -rest
            if not forbidden & bit:
                count += 1
                forbidden |= co_cover[bit.bit_length() - 1]
                if forbidden & uncovered == uncovered:
                    break
            rest ^= bit
        return count

    # Two greedy upper bounds.
    uncovered = full
    best = 0
    while uncovered:
        best_mask = 0
        best_gain = -1
        for mask in masks:
            gain = (mask & uncovered).bit_count()
            if gain > best_gain:
                best_gain = gain
                best_mask = mask
        uncovered &= ~best_mask
        best += 1
    uncovered = full
    count = 0
    while uncovered:
        element = (uncovered & -uncovered).bit_length() - 1
        best_mask = 0
        best_gain = -1
        for mask in covering[element]:
            gain = (mask & uncovered).bit_count()
            if gain > best_gain:
                best_gain = gain
                best_mask = mask
        uncovered &= ~best_mask
        count += 1
    if count < best:
        best = count
    lower = (universe + max_size - 1) // max_size
    packed = packing_bound(full)
    if packed > lower:
        lower = packed
    if best == lower:
        return best

    seen = {}
    holder = [best]

    def search(uncovered, depth):
        if not uncovered:
            if depth < holder[0]:
                holder[0] = depth
            return
        if depth + (uncovered.bit_count() + max_size - 1) // max_size >= holder[0]:
            return
        if depth + packing_bound(uncovered) >= holder[0]:
            return
        previous = seen.get(uncovered)
        if previous is not None and previous <= depth:
            return
        seen[uncovered] = depth
        element = (uncovered & -uncovered).bit_length() - 1
        candidates = []
        for mask in covering[element]:
            part = mask & uncovered
            if not any(part | other == other for other in candidates):
                candidates = [other for other in candidates
                              if other | part != part]
                candidates.append(part)
        candidates.sort(key=int.bit_count, reverse=True)
        for part in candidates:
            search(uncovered & ~part, depth + 1)

    search(full, 0)
    return holder[0]


def main():
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as handle:
        numbers = list(map(int, handle.read().split()))
    answers = []
    if numbers:
        position = 1
        for _ in range(numbers[0]):
            universe, count = numbers[position], numbers[position + 1]
            position += 2
            masks = []
            for _ in range(count):
                size = numbers[position]
                position += 1
                mask = 0
                for element in numbers[position:position + size]:
                    mask |= 1 << element
                position += size
                masks.append(mask)
            answers.append(str(solve_one(universe, masks)))
    with open("/output/" + name[:-3] + ".out", "w") as handle:
        handle.write("\n".join(answers) + ("\n" if answers else ""))


main()
