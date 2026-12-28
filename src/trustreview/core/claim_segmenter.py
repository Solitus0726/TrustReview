# claim segmenter spec (T1.6): this is the foundation of the whole feature family; the rules are fixed here and both implementations are given in the same file.
#
# v1 (main line, project default; edge_weight.py has been this version since 2026-09):
# 1) Split with the regex (?<=[.!?])\s+ (sentence-final punctuation followed by whitespace);
# 2) Strip leading and trailing whitespace;
# 3) Drop segments with word count < min_words (main case min_words=5; paper-side paragraphs min_words=3);
# 4) If the result after filtering is empty, use the whole text as one segment (no empty list);
# 5) No length limit: no truncation; overlong segments go into TF-IDF as-is. Semantic version (bge, max_seq_length=512 subword)
# Silently truncates overly long segments; the script reports the share of segments with >400 words for the record.
# v2 (robustness control, not the main definition):
# 1) First replace the periods in common abbreviations with equal-length placeholders (et al. / e.g. / i.e. / Fig. / Eq. / Sec. / Tab. / vs. /
# cf. / Dr. / Mr. / Ms. / No. / approx. / etc.) to avoid splitting at abbreviations;
# 2) Split on (?<=[.!?])\s+ or newlines (reviews often use newlines to separate items; v1 does not recognize newlines);
# 3) Otherwise same as v1 (same min_words filter, same empty fallback, same no length limit).
# Criterion: report the boundary overlap rate and downstream AUC difference between v1 and v2 in results/T1.6-claimsegmenter_specification.md;
# As long as the downstream AUC difference is within ±0.01 (equivalence bound), use v1 as the reference (main line unchanged, v2 only for robustness).

import re

VERSION_DEFAULT = "v1"
SUPPORTED = ("v1", "v2")

SENT_SPLIT_V1 = re.compile(r"(?<=[.!?])\s+")
SENT_SPLIT_V2 = re.compile(r"(?<=[.!?])\s+|\n+")

# Periods in abbreviations: match "abbreviation + period" only at word boundaries; on replacement, swap the period for an equal-length placeholder so offsets stay aligned with the original text.
# Note: variable-width lookbehind cannot be used (Python 3.8 re does not support it); match the whole segment and then change the last character.
ABBREV = r"\b(?:et al|e\.g|i\.e|Fig|Eq|Sec|Tab|vs|cf|Dr|Mr|Ms|No|approx|etc|Ref|Vol|pp)\."
ABBREV_DOT = re.compile(ABBREV)
PLACEHOLDER = "\x01"


def piece_offsets(text, version=VERSION_DEFAULT):
    # Return the (start, end) offsets of the split segments (no min_words filtering); offsets are valid against the original text
    s = str(text)
    if version == "v1":
        protected = s
        pat = SENT_SPLIT_V1
    elif version == "v2":
        protected = ABBREV_DOT.sub(lambda m: m.group(0)[:-1] + PLACEHOLDER, s)
        pat = SENT_SPLIT_V2
    else:
        raise ValueError('Unknown splitter version: %s (supported: %s)' % (version, "/".join(SUPPORTED)))
    spans = []
    pos = 0
    for m in pat.finditer(protected):
        spans.append((pos, m.start()))
        pos = m.end()
    spans.append((pos, len(protected)))
    out = []
    for a, b in spans:
        seg = s[a:b]
        lead = len(seg) - len(seg.lstrip())
        trail = len(seg) - len(seg.rstrip())
        a2, b2 = a + lead, b - trail
        if b2 > a2:
            out.append((a2, b2))
    return out


def sentences(text, min_words=5, version=VERSION_DEFAULT):
    # Same semantics as edge_weight.sentences: if the filtered result is empty, fall back to the whole paragraph as one entry
    s = str(text)
    parts = [s[a:b] for a, b in piece_offsets(s, version) if len(s[a:b].split()) >= min_words]
    return parts if parts else [s]


def offset_overlap(offsets_a, offsets_b, tol=1):
    # Boundary (segment start) overlap rate: match the start sets of A and B within ±tol characters, return (matched, jaccard)
    a = sorted(o[0] for o in offsets_a)
    b = sorted(o[0] for o in offsets_b)
    used = [False] * len(b)
    matched = 0
    j = 0
    for x in a:
        while j < len(b) and b[j] < x - tol:
            j += 1
        k = j
        while k < len(b) and b[k] <= x + tol:
            if not used[k]:
                used[k] = True
                matched += 1
                break
            k += 1
    union = len(a) + len(b) - matched
    return matched, (matched / union if union else 1.0)


def spec_text():
    return __doc__
