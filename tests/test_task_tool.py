import pytest
from unittest.mock import patch, MagicMock


def _make_tool():
    with patch("tools.task_tool.settings") as ms:
        ms.db_path = ":memory:"
        from tools.task_tool import TaskTool
        return TaskTool(db_path=":memory:")


def test_add_and_list_task():
    tool = _make_tool()
    tool.add_task("Buy milk")
    tasks = tool.list_tasks()
    assert any(t["title"] == "Buy milk" for t in tasks)


def test_complete_task():
    tool = _make_tool()
    task_id = tool.add_task("Write report")
    tool.complete_task(task_id)
    tasks = tool.list_tasks(status="done")
    assert any(t["id"] == task_id and t["status"] == "done" for t in tasks)


def test_list_returns_only_pending_by_default():
    tool = _make_tool()
    id1 = tool.add_task("Alpha")
    id2 = tool.add_task("Beta")
    tool.complete_task(id1)
    pending = tool.list_tasks()
    ids = [t["id"] for t in pending]
    assert id1 not in ids
    assert id2 in ids
