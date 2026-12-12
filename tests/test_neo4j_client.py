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
