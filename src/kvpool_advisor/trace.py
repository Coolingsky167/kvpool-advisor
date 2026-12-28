"""05: immutable block identities for a repeatable, ordered request stream."""

from dataclasses import dataclass

from .policy import prefix_geometry


@dataclass(frozen=True, slots=True)
class Request:
    group: int
    tokens: int
    # Each integer identifies the entire prefix ending at this Full block.
    # Producers must assign distinct ids to suffixes on different branches.
    keys: tuple[int, ...]


def synthetic_trace(load: dict, full: int, shared: int) -> tuple[Request, ...]:
    """Assign disjoint ranges to shared prefixes and request-private suffixes."""
    n, groups = load["data_num"], load["prefix_groups"]
    result = []
    for i in range(n):
        group = i % groups
        prefix = group * shared
        private = groups * shared + i * (full - shared)
        keys = tuple(range(prefix, prefix + shared)) + tuple(range(private, private + full - shared))
        result.append(Request(group + 1, load["input_len"], keys))
    return tuple(result)


def prefix_warmup_count(load: dict) -> int:
    """AISBench probes every generated prefix, even ones absent from the test set."""
    if not load.get("prefix_test") or not load["shared_tokens"] or not load["data_num"]:
        return 0
    return load["prefix_num"] * load.get("dp", 1)


def prefix_warmup(load: dict, block_size: int, lookahead=0, *, include_tail=False) -> tuple[Request, ...]:
    """Standalone short prompts, with the same complete prefix identities as the test.

    Only the single-level adapter includes partial pages. A short prompt's
    partial page cannot be a hit for a longer prompt at the same position.
    """
    count = prefix_warmup_count(load)
    if not count:
        return ()
    n, groups = load["data_num"], load["prefix_groups"]
    length, tokens = load["input_len"], load["shared_tokens"]
    full, shared = prefix_geometry(length, tokens, block_size, lookahead)
    tail = include_tail and bool(max(0, tokens - lookahead) % block_size)
    if include_tail:
        full += int(bool(max(0, length - lookahead) % block_size))
        if tokens == length:
            shared, tail = full, False
    if n + count > 10_000 or count * (shared + tail) > 1_000_000:
        raise ValueError("含前缀预热的回放规模过大，请减少请求条数、前缀组数、dp 或块数")

    # Preserve synthetic_trace's namespace for all formal requests. Extra
    # groups and the short prompts' partial pages follow its private suffixes.
    first_extra = groups * shared + n * (full - shared)
    first_tail = first_extra + (load["prefix_num"] - groups) * shared
    result = []
    for i in range(load["prefix_num"]):
        start = i * shared if i < groups else first_extra + (i - groups) * shared
        keys = tuple(range(start, start + shared))
        if tail:
            keys += (first_tail + i,)
        result.extend([Request(i + 1, tokens, keys)] * load.get("dp", 1))
    return tuple(result)
