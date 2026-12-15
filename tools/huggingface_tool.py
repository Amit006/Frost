"""Search Hugging Face public models and datasets."""
import requests

from core.logging_setup import get_logger

logger = get_logger(__name__)

MODEL_URL = "https://huggingface.co/api/models"
DATASET_URL = "https://huggingface.co/api/datasets"
TIMEOUT = 8


class HuggingFaceTool:
    def search_models(self, query: str, max_results: int = 5) -> str:
        return self._search(MODEL_URL, query, "model", max_results)

    def search_datasets(self, query: str, max_results: int = 5) -> str:
        return self._search(DATASET_URL, query, "dataset", max_results)

    def _search(self, url: str, query: str, kind: str, max_results: int) -> str:
        query = query.strip()
        if not query:
            return f"Please provide a Hugging Face {kind} query."

        max_results = max(1, min(max_results, 20))
        try:
            response = requests.get(
                url,
                params={
                    "search": query,
                    "sort": "downloads",
                    "direction": "-1",
                    "limit": max_results,
                },
                timeout=TIMEOUT,
                headers={"Accept": "application/json"},
            )
            response.raise_for_status()
            records = response.json()
            if not records:
                return f"No Hugging Face {kind}s found for '{query}'."

            lines = []
            for record in records:
                name = record.get("id") or record.get("modelId") or "unknown"
                downloads = record.get("downloads")
                likes = record.get("likes")
                details = []
                if downloads is not None:
                    details.append(f"{downloads:,} downloads")
                if likes is not None:
                    details.append(f"{likes:,} likes")
                suffix = f" ({', '.join(details)})" if details else ""
                lines.append(f"- {name}{suffix}: https://huggingface.co/{name}")
            return "\n".join(lines)
        except requests.RequestException as exc:
            logger.error("HuggingFace %s search failed: %s", kind, exc)
            return f"Couldn't reach Hugging Face while searching {kind}s."
        except Exception as exc:
            logger.error("HuggingFaceTool error: %s", exc)
            return f"Something went wrong while searching Hugging Face {kind}s."
