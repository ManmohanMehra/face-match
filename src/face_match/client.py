"""HTTP client for communicating with the Face Match FastAPI service."""

from typing import Any
import httpx


class FaceMatchAPIError(RuntimeError):
    """Raised when the Face Match API returns an error or cannot be reached."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class FaceMatchClient:
    """Thin synchronous HTTP client used by the Streamlit UI."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        timeout: float = 300.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(
        self,
        method: str,
        path: str,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> Any:
        url = f"{self.base_url}{path}"
        read_timeout = self.timeout if timeout is None else timeout
        client_timeout = httpx.Timeout(
            connect=10.0,
            read=read_timeout,
            write=60.0,
            pool=10.0,
        )
        try:
            with httpx.Client(timeout=client_timeout) as client:
                response = client.request(method, url, **kwargs)
        except httpx.TimeoutException as exc:
            raise FaceMatchAPIError(
                f"Request to {url} timed out after {read_timeout:.0f}s. "
                "If this is the first run, the backend may still be downloading FaceNet weights."
            ) from exc
        except httpx.RequestError as exc:
            raise FaceMatchAPIError(
                f"Could not reach Face Match API at {self.base_url}: {exc}"
            ) from exc

        if response.status_code >= 400:
            detail = response.text
            try:
                payload = response.json()
                if isinstance(payload, dict) and "detail" in payload:
                    detail = str(payload["detail"])
            except ValueError:
                pass
            raise FaceMatchAPIError(detail, status_code=response.status_code)

        if response.headers.get("content-type", "").startswith("application/json"):
            return response.json()
        return response.content

    def health(self) -> dict[str, Any]:
        """Fetch service health and runtime metadata."""
        return self._request("GET", "/health", timeout=5.0)

    def verify(
        self,
        image_a: tuple[str, bytes, str],
        image_b: tuple[str, bytes, str],
        threshold: float,
        enforce_quality: bool = False,
    ) -> dict[str, Any]:
        """Run 1:1 verification between two images."""
        return self._request(
            "POST",
            "/verify",
            params={"threshold": threshold, "enforce_quality": enforce_quality},
            files={"image_a": image_a, "image_b": image_b},
        )

    def enroll(
        self,
        name: str,
        image: tuple[str, bytes, str],
        label: str = "",
        enforce_quality: bool = False,
    ) -> dict[str, Any]:
        """Enroll a face into the 1:N Qdrant gallery."""
        return self._request(
            "POST",
            "/gallery/enroll",
            params={"enforce_quality": enforce_quality},
            data={"name": name, "label": label},
            files={"image": image},
        )

    def search(
        self,
        image: tuple[str, bytes, str],
        top_k: int,
        threshold: float,
        enforce_quality: bool = False,
    ) -> dict[str, Any]:
        """Search the 1:N Qdrant gallery for the closest matches to `image`."""
        return self._request(
            "POST",
            "/gallery/search",
            params={
                "top_k": top_k,
                "threshold": threshold,
                "enforce_quality": enforce_quality,
            },
            files={"image": image},
        )

    def list_entries(
        self,
        search: str | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> dict[str, Any]:
        """List enrolled faces in the gallery with optional search and pagination."""
        params: dict[str, Any] = {}
        if search:
            params["search"] = search
        if limit is not None:
            params["limit"] = limit
            params["offset"] = offset
        return self._request("GET", "/gallery/entries", params=params or None)

    def get_thumbnail(self, entry_id: str) -> bytes | None:
        """Download JPEG thumbnail bytes for a gallery entry, or None if unavailable."""
        try:
            return self._request("GET", f"/gallery/entries/{entry_id}/thumbnail")
        except FaceMatchAPIError:
            return None

    def delete_entry(self, entry_id: str) -> dict[str, Any]:
        """Delete a single entry from the gallery."""
        return self._request("DELETE", f"/gallery/entries/{entry_id}")

    def clear_gallery(self) -> dict[str, Any]:
        """Delete all entries from the gallery."""
        return self._request("DELETE", "/gallery/entries")
