"""Ground-truth-independent draft-state construction for C2B training."""


def augment_draft_states(draft, duration, count):
    start, end = map(float, draft)
    if count == 1:
        return [("base", [start, end])]
    if count != 9:
        raise ValueError(f"unsupported draft state count: {count}")
    step = min(max(0.15 * (end - start), 1.0), 4.0)
    candidates = (
        ("base", (start, end)),
        ("left_expand", (start - step, end)),
        ("left_shrink", (start + step, end)),
        ("right_shrink", (start, end - step)),
        ("right_expand", (start, end + step)),
        ("both_expand", (start - step, end + step)),
        ("both_shrink", (start + step, end - step)),
        ("shift_early", (start - step, end - step)),
        ("shift_late", (start + step, end + step)),
    )
    states = []
    seen = set()
    for name, values in candidates:
        left = min(max(float(values[0]), 0.0), float(duration))
        right = min(max(float(values[1]), 0.0), float(duration))
        if right <= left + 0.1:
            continue
        key = round(left, 6), round(right, 6)
        if key not in seen:
            seen.add(key)
            states.append((name, [left, right]))
    return states


def training_draft_states(draft, duration, count, policy="neighborhood"):
    states = augment_draft_states(draft, duration, count)
    if policy == "neighborhood":
        return states
    if policy != "repeat_base":
        raise ValueError(f"unsupported draft state policy: {policy}")
    if count != 9:
        raise ValueError("repeat_base requires train_states=9")
    base = list(map(float, draft))
    return [
        (f"base_repeat_{index}", list(base))
        for index in range(len(states))
    ]
