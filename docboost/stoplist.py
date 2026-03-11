"""Boilerplate phrase filter for docboost extractor output."""

BOILERPLATE_PHRASES: list[str] = [
    # Transitional
    "as noted above", "as mentioned earlier", "as discussed above",
    "as previously stated", "as noted earlier", "as described above",
    "as shown above", "as indicated above", "as outlined above",
    "it should be noted", "it is worth noting", "it is important to note",
    "it is worth mentioning", "it is important to mention",
    # Academic filler
    "this paper presents", "this paper proposes", "this study presents",
    "the results show", "the results indicate", "the results demonstrate",
    "as demonstrated", "as illustrated", "as shown in",
    "in this paper", "in this study", "in this work",
    "in this section", "in the following section",
    # Legal / regulatory
    "the undersigned", "whereas", "in accordance with",
    "notwithstanding", "pursuant to", "hereinafter referred to",
    "the party of the first part", "in witness whereof",
    # Connective tissue
    "in other words", "for example", "for instance",
    "in addition to", "as a result", "as such",
    "in conclusion", "in summary", "to summarize",
    "on the other hand", "on the contrary", "in contrast",
    "furthermore", "moreover", "however", "therefore",
    "in general", "in particular", "in fact",
]


def filter_boilerplate(
    phrases: list[str],
    extra_stoplist: list[str] | None = None,
) -> list[str]:
    """
    Remove boilerplate phrases from the extracted phrase list.
    Case-insensitive matching. Supports an optional extra_stoplist
    for domain-specific noise.
    """
    combined: set[str] = {p.lower() for p in BOILERPLATE_PHRASES}
    if extra_stoplist:
        combined |= {p.lower() for p in extra_stoplist}

    return [
        phrase for phrase in phrases
        if phrase.lower() not in combined
        and not any(phrase.lower().startswith(stop) for stop in combined)
    ]
