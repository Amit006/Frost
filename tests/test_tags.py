from memory.tags import (
    MAX_TAGS,
    TAGS,
    build_search_text,
    lucene_query,
    merge_tags,
    node_text,
    normalize_tags,
    query_terms,
    tag_text,
)


def test_vocabulary_is_lowercase_and_has_core_tags():
    for tag in ("job-search", "interview", "learning", "cert", "dsa", "instagram-ai",
                "undifinedz", "frost", "english", "decision"):
        assert tag in TAGS
    assert all(t == t.lower() and " " not in t for t in TAGS)


def test_tag_text_finds_topics_and_caps_at_three():
    tags = tag_text("IBM sent a coding test after the recruiter call; practising LeetCode DSA and "
                    "a LangChain RAG course for my AWS certification exam")
    assert 1 <= len(tags) <= MAX_TAGS
    assert set(tags) <= set(TAGS)
    assert "interview" in tags or "job-search" in tags or "dsa" in tags


def test_tag_text_ranks_by_hits():
    assert tag_text("leetcode leetcode dsa, then one email")[0] == "dsa"


def test_tag_text_matches_whole_words_only():
    assert tag_text("my jobsite password") == []        # "job" inside "jobsite"
    assert tag_text("rage quit") == []                   # "rag" inside "rage"


def test_channel_name_does_not_count_as_english_practice():
    assert tag_text("Posted a reel on Amit with AI in simple English") == ["instagram-ai"]


def test_wake_word_does_not_tag_frost():
    assert "frost" not in tag_text("Hey Frost, add a task to apply for the job")
    assert "frost" in tag_text("fix the wake word bug in frost")


def test_tag_text_empty():
    assert tag_text("") == [] and tag_text(None) == []


def test_normalize_tags_filters_dedupes_and_caps():
    assert normalize_tags(["DSA", "dsa", "unknown", 3, "cert", "english", "frost"]) == ["dsa", "cert", "english"]
    assert normalize_tags(None) == []


def test_merge_tags_keeps_existing_first():
    assert merge_tags(["english"], "leetcode dsa practice") == ["english", "dsa"]


def test_node_text_reads_mcp_memory_shape_and_splits_type():
    text = node_text({"name": "Past tense slip", "type": "EnglishMistake",
                      "observations": ["2026-11-20: said 'I have went'", None]})
    assert "Past tense slip" in text and "English Mistake" in text and "have went" in text
    assert "english" in tag_text(text)


def test_build_search_text_appends_tags():
    st = build_search_text({"content": "Passed AWS exam"}, ["cert"])
    assert st.startswith("Passed AWS exam") and st.endswith("cert")


def test_lucene_query_escapes_and_fuzzes():
    q = lucene_query('IBM test: "C++" (urgent)')
    # punctuation and one-letter words are dropped, so nothing can break Lucene syntax
    assert q == 'ibm OR test OR urgent OR urgent~1 OR "ibm test urgent"^2'
    assert lucene_query("") == "" and lucene_query("!!!") == ""


def test_lucene_query_escapes_special_characters_inside_terms():
    q = lucene_query("follow-up")
    assert "follow\\-up" in q


def test_query_terms_lowercases():
    assert query_terms("IBM Test") == ["ibm", "test"]
