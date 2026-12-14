def test_settings_loads_neo4j():
    from config.settings import settings
    assert settings.neo4j_uri.startswith("bolt://")
    assert settings.neo4j_user == "neo4j"
    assert settings.neo4j_password != ""


def test_settings_loads_anthropic():
    from config.settings import settings
    assert settings.anthropic_api_key.startswith("sk-ant")


def test_settings_tts_voice_default():
    from config.settings import settings
    assert settings.tts_voice == "en-GB-RyanNeural"


def test_settings_paths(tmp_path):
    from config.settings import Settings
    s = Settings(
        neo4j_password="test",
        anthropic_api_key="sk-ant-test",
        db_path=str(tmp_path / "local.db"),
        log_path=str(tmp_path / "frost.log"),
    )
    assert str(s.db_path).endswith("local.db")
