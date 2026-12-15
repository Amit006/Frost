from unittest.mock import MagicMock, patch
import pytest


@pytest.fixture
def mock_neo4j():
    session = MagicMock()
    session.__enter__ = MagicMock(return_value=session)
    session.__exit__ = MagicMock(return_value=False)
    session.run.return_value = MagicMock(data=MagicMock(return_value=[]))
    driver = MagicMock()
    driver.session.return_value = session
    return driver, session


def test_save_conversation_calls_create(mock_neo4j):
    driver, session = mock_neo4j
    # Patch after module already imported — patch replaces the name in-module
    with patch("memory.neo4j_client.GraphDatabase") as gdb:
        gdb.driver.return_value = driver
        from memory.neo4j_client import Neo4jClient
        Neo4jClient().save_conversation("hi", "hello", "neutral")
    assert session.run.called
    query = session.run.call_args[0][0]
    assert "FrostConversation" in query


def test_save_conversation_survives_db_error(mock_neo4j):
    driver, session = mock_neo4j
    session.run.side_effect = Exception("DB down")
    with patch("memory.neo4j_client.GraphDatabase") as gdb:
        gdb.driver.return_value = driver
        from memory.neo4j_client import Neo4jClient
        Neo4jClient().save_conversation("hi", "hello")  # must not raise


def test_search_memory_returns_list(mock_neo4j):
    driver, session = mock_neo4j
    session.run.return_value = MagicMock(
        data=MagicMock(return_value=[{"content": "fact", "labels": ["Memory"]}])
    )
    with patch("memory.neo4j_client.GraphDatabase") as gdb:
        gdb.driver.return_value = driver
        from memory.neo4j_client import Neo4jClient
        result = Neo4jClient().search_memory("fact")
    assert isinstance(result, list)


def _client(driver):
    with patch("memory.neo4j_client.GraphDatabase") as gdb:
        gdb.driver.return_value = driver
        from memory.neo4j_client import Neo4jClient
        return Neo4jClient()


def test_save_conversation_adds_tags_and_search_text(mock_neo4j):
    driver, session = mock_neo4j
    _client(driver).save_conversation("I practised leetcode dsa today", "Nice work on DSA.")
    kwargs = session.run.call_args.kwargs
    assert kwargs["tags"] == ["dsa"]
    assert "leetcode" in kwargs["st"] and kwargs["st"].endswith("dsa")
    assert "tags:$tags" in session.run.call_args[0][0]


def test_save_conversation_keeps_caller_tags_first(mock_neo4j):
    driver, session = mock_neo4j
    _client(driver).save_conversation("leetcode", "ok", tags=["decision", "bogus"])
    assert session.run.call_args.kwargs["tags"] == ["decision", "dsa"]


def test_save_conversation_stores_mood_detail_properties(mock_neo4j):
    driver, session = mock_neo4j
    _client(driver).save_conversation(
        "hi", "hello", "stressed",
        mood_detail={"mood_face": "neutral", "mood_voice": "stressed", "mood_confidence": 0.8,
                     "not_a_mood_field": "dropped"},
    )
    kwargs = session.run.call_args.kwargs
    assert kwargs["extra"] == {"mood_face": "neutral", "mood_voice": "stressed", "mood_confidence": 0.8}
    assert "SET c += $extra" in session.run.call_args[0][0]


def test_save_conversation_without_mood_detail_defaults_empty_extra(mock_neo4j):
    driver, session = mock_neo4j
    _client(driver).save_conversation("hi", "hello")
    assert session.run.call_args.kwargs["extra"] == {}


def test_save_fact_uses_whitelisted_label_and_params(mock_neo4j):
    driver, session = mock_neo4j
    _client(driver).save_fact("Decided to go with LangGraph", label="Decision")
    query = session.run.call_args[0][0]
    kwargs = session.run.call_args.kwargs
    assert query.startswith("CREATE (m:Decision)")
    assert kwargs["c"] == "Decided to go with LangGraph"
    assert "decision" in kwargs["tags"] and "genai" in kwargs["tags"]


def test_save_fact_rejects_unsafe_label(mock_neo4j):
    driver, session = mock_neo4j
    _client(driver).save_fact("x", label="Memory) DETACH DELETE (n")
    query = session.run.call_args[0][0]
    assert query.startswith("CREATE (m:Memory)")
    assert "DELETE" not in query
    assert session.run.call_args.kwargs["props"]["kind"].startswith("Memory) DETACH")


def test_save_fact_drops_bad_and_reserved_property_keys(mock_neo4j):
    driver, session = mock_neo4j
    _client(driver).save_fact("x", properties={"topic": "rag", "bad key}": 1,
                                                "tags": ["x"], "nested": {"a": 1}})
    assert session.run.call_args.kwargs["props"] == {"topic": "rag"}


def test_search_memory_uses_fulltext_index(mock_neo4j):
    driver, session = mock_neo4j
    session.run.return_value = MagicMock(data=MagicMock(return_value=[
        {"content": "IBM coding test", "name": None, "observations": [], "tags": ["interview"],
         "labels": ["Memory"], "score": 2.5},
    ]))
    result = _client(driver).search_memory("IBM test")
    query = session.run.call_args[0][0]
    assert "db.index.fulltext.queryNodes" in query
    assert session.run.call_args.kwargs["index"] == "frost_memory_search"
    assert result == [{"content": "IBM coding test", "tags": ["interview"],
                       "labels": ["Memory"], "score": 2.5}]


def test_search_memory_falls_back_when_index_missing(mock_neo4j):
    driver, session = mock_neo4j
    fallback = MagicMock(data=MagicMock(return_value=[
        {"content": "AWS cert", "observations": ["a", "b", "c", "d", "e", "f", "g"],
         "labels": ["Memory"], "hits": 1},
    ]))
    session.run.side_effect = [Exception("There is no such fulltext schema index"),
                               MagicMock(), fallback]
    result = _client(driver).search_memory("aws cert")
    queries = [c[0][0] for c in session.run.call_args_list]
    assert "queryNodes" in queries[0]
    assert queries[1].startswith("CREATE FULLTEXT INDEX frost_memory_search IF NOT EXISTS")
    assert "CONTAINS" in queries[2] and "observations" in queries[2]
    assert session.run.call_args.kwargs["terms"] == ["aws", "cert"]
    assert len(result[0]["observations"]) == 5


def test_search_memory_falls_back_when_fulltext_finds_nothing(mock_neo4j):
    driver, session = mock_neo4j
    _client(driver).search_memory("frost")
    queries = [c[0][0] for c in session.run.call_args_list]
    assert len(queries) == 2 and "CONTAINS" in queries[1]


def test_search_memory_empty_query_skips_db(mock_neo4j):
    driver, session = mock_neo4j
    assert _client(driver).search_memory("  ?! ") == []
    assert not session.run.called


def test_search_by_tag_rejects_unknown_tag(mock_neo4j):
    driver, session = mock_neo4j
    assert _client(driver).search_by_tag("not-a-tag") == []
    assert not session.run.called


def test_search_by_tag_queries_tag_param(mock_neo4j):
    driver, session = mock_neo4j
    _client(driver).search_by_tag("DSA")
    assert session.run.call_args.kwargs["tag"] == "dsa"


def test_create_search_index_query_covers_mcp_and_frost_nodes():
    from memory.neo4j_client import create_search_index_query
    q = create_search_index_query()
    assert "IF NOT EXISTS" in q
    for part in ("Memory", "FrostConversation", "n.name", "n.observations", "n.tags", "n.search_text"):
        assert part in q
