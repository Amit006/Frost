from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str

    anthropic_api_key: str
    openai_api_key: str = ""
    openrouter_api_key: str = ""
    tavily_api_key: str = ""

    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_project: str = "frost"

    porcupine_access_key: str = ""
    porcupine_keyword_path: str = ""

    tts_voice: str = "en-GB-RyanNeural"
    whisper_model: str = "base"

    base_dir: Path = Path(__file__).resolve().parent.parent
    db_path: Path = Path(__file__).resolve().parent.parent / "db" / "local.db"
    faiss_index_path: Path = Path(__file__).resolve().parent.parent / "db" / "faiss_index"
    log_path: Path = Path(__file__).resolve().parent.parent / "logs" / "frost.log"

    # Local file search (hybrid FAISS + BM25). Folders are allow-listed:
    # nothing outside FILE_SEARCH_ROOTS is ever indexed. Separate with ";".
    file_search_roots: str = ""
    file_embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    file_search_max_mb: float = 10.0

    fast_model: str = "claude-haiku-5-5"
    smart_model: str = "claude-sonnet-5-5"

    @property
    def file_search_root_paths(self) -> list[Path]:
        return [
            Path(part.strip()).expanduser()
            for part in self.file_search_roots.split(";")
            if part.strip()
        ]

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
