import json


def test_logger_writes_json(tmp_path):
    from core.logging_setup import setup_logging, get_logger
    log_file = tmp_path / "test.log"
    setup_logging(log_path=str(log_file))
    get_logger("test.module").info("hello frost")
    entry = json.loads(log_file.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert entry["msg"] == "hello frost"
    assert entry["level"] == "INFO"
    assert "ts" in entry


def test_logger_includes_module(tmp_path):
    from core.logging_setup import setup_logging, get_logger
    log_file = tmp_path / "t2.log"
    setup_logging(log_path=str(log_file))
    get_logger("frost.voice").error("broken")
    entry = json.loads(log_file.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert entry["module"] == "frost.voice"
    assert entry["level"] == "ERROR"
