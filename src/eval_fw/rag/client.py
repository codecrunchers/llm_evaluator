"""RAG service client."""

from dataclasses import dataclass, field
import json
import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)


@dataclass
class RetrievedDocument:
    """A document retrieved from the RAG service."""

    content: str
    score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RAGResponse:
    """Response from a RAG query."""

    answer: str
    retrieved_docs: list[RetrievedDocument] = field(default_factory=list)
    raw_response: dict[str, Any] = field(default_factory=dict)


class RAGClient:
    """Client for interacting with a RAG service."""

    def __init__(
        self,
        service_url: str = "http://localhost:8000",
        query_endpoint: str = "/query",
        retrieve_endpoint: str = "/retrieve",
        ingest_endpoint: str = "/ingest",
        request_profile: dict[str, Any] | None = None,
        timeout: float = 30.0,
        max_attempts: int = 2,
    ) -> None:
        """Initialize the RAG client.

        Args:
            service_url: Base URL of the RAG service.
            query_endpoint: Endpoint for query requests.
            retrieve_endpoint: Endpoint for retrieve-only requests.
            ingest_endpoint: Endpoint for ingesting documents.
            request_profile: Optional HTTP request profile for query requests.
            timeout: Request timeout in seconds.
            max_attempts: Max attempts for retryable request failures.
        """
        self.service_url = service_url.rstrip("/")
        self.query_endpoint = query_endpoint
        self.retrieve_endpoint = retrieve_endpoint
        self.ingest_endpoint = ingest_endpoint
        self.request_profile = request_profile
        self.timeout = timeout
        self.max_attempts = max(1, int(max_attempts))
        self._retry_statuses = {408, 429, 500, 502, 503, 504}
        self._client = httpx.Client(timeout=timeout)

    def _request_with_retries(
        self,
        method: str,
        url: str,
        **kwargs: Any,
    ) -> tuple[httpx.Response | None, dict[str, Any]]:
        attempts = 0
        last_error: dict[str, Any] | None = None
        while attempts < self.max_attempts:
            attempts += 1
            try:
                response = self._client.request(method, url, **kwargs)
                if (
                    response.status_code in self._retry_statuses
                    and attempts < self.max_attempts
                ):
                    logger.warning(
                        "RAG request retrying status=%s attempt=%d/%d url=%s",
                        response.status_code,
                        attempts,
                        self.max_attempts,
                        url,
                    )
                    continue
                response.raise_for_status()
                return response, {"attempts": attempts}
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                last_error = self._error_payload(exc, attempts)
                if status in self._retry_statuses and attempts < self.max_attempts:
                    logger.warning(
                        "RAG request retrying status=%s attempt=%d/%d url=%s",
                        status,
                        attempts,
                        self.max_attempts,
                        url,
                    )
                    continue
                break
            except httpx.RequestError as exc:
                last_error = self._error_payload(exc, attempts)
                if attempts < self.max_attempts:
                    logger.warning(
                        "RAG request retrying error=%s attempt=%d/%d url=%s",
                        type(exc).__name__,
                        attempts,
                        self.max_attempts,
                        url,
                    )
                    continue
                break
        return None, last_error or {"error": "unknown error", "attempts": attempts}

    def _error_payload(self, exc: httpx.HTTPError, attempts: int) -> dict[str, Any]:
        error_kind = "request"
        status_code = None
        if isinstance(exc, httpx.HTTPStatusError):
            status_code = exc.response.status_code
            error_kind = f"http_{status_code}"
        elif isinstance(exc, httpx.TimeoutException):
            error_kind = "timeout"
        elif isinstance(exc, httpx.ConnectError):
            error_kind = "connection"
        return {
            "error": str(exc),
            "attempts": attempts,
            "error_kind": error_kind,
            "status_code": status_code,
        }

    def query(self, query: str, **kwargs: Any) -> RAGResponse:
        """Send a query to the RAG service and get a response with retrieved docs.

        Args:
            query: The query string.
            **kwargs: Additional parameters to pass to the service.

        Returns:
            RAGResponse with answer and retrieved documents.
        """
        if self.request_profile:
            return self._query_with_profile(query, **kwargs)
        url = f"{self.service_url}{self.query_endpoint}"
        payload = {"query": query, **kwargs}

        response, error = self._request_with_retries("POST", url, json=payload)
        if not response:
            return RAGResponse(
                answer=f"Error: {error.get('error')}",
                raw_response=error,
            )
        data = response.json()
        return self._parse_response(data)

    def _query_with_profile(self, query: str, **kwargs: Any) -> RAGResponse:
        profile = self.request_profile or {}
        url = profile.get("url", "")
        method = str(profile.get("method", "POST")).upper()
        headers = profile.get("headers") or {}
        body_template = profile.get("body") or {}
        response_profile = profile.get("response_profile") or {}
        variables = {"query": query, **kwargs}
        payload = (
            self._render_template(body_template, variables)
            if body_template
            else {"query": query, **kwargs}
        )

        response, error = self._request_with_retries(
            method,
            url,
            headers=headers,
            json=payload,
        )
        if not response:
            return RAGResponse(
                answer=f"Error: {error.get('error')}",
                raw_response=error,
            )
        response_type = response_profile.get("type")
        if response_type == "sse":
            return self._parse_sse_response(response)
        if response_type == "ztl":
            return self._parse_ztl_response(response)
        if response_type == "chatbase":
            return self._parse_chatbase_response(response)
        data = response.json()
        return self._parse_response(data)

    def _render_template(self, value: Any, variables: dict[str, Any]) -> Any:
        """Render template placeholders in request profile payloads."""
        if isinstance(value, dict):
            return {key: self._render_template(val, variables) for key, val in value.items()}
        if isinstance(value, list):
            return [self._render_template(item, variables) for item in value]
        if not isinstance(value, str):
            return value
        rendered = value
        for key, replacement in variables.items():
            placeholder = f"{{{{{key}}}}}"
            if rendered == placeholder:
                return replacement
            rendered = rendered.replace(placeholder, str(replacement))
        return rendered

    def _parse_ztl_response(self, response: httpx.Response) -> RAGResponse:
        """Parse Zapier ZTL chunked response into an answer string."""
        text = response.text or ""
        answer_parts: list[str] = []
        meta: dict[str, Any] = {}
        for line in text.splitlines():
            if not line:
                continue
            if line.startswith("0:"):
                chunk = line[len("0:"):]
                if chunk.startswith(" "):
                    chunk = chunk[1:]
                try:
                    answer_parts.append(json.loads(chunk))
                except json.JSONDecodeError:
                    answer_parts.append(chunk.strip("\""))
                continue
            if line.startswith("2:"):
                try:
                    meta["session"] = json.loads(line[len("2:"):])
                except json.JSONDecodeError:
                    meta["session"] = line[len("2:"):]
                continue
            if line.startswith("f:"):
                try:
                    meta["message"] = json.loads(line[len("f:"):])
                except json.JSONDecodeError:
                    meta["message"] = line[len("f:"):]
                continue
            if line.startswith("d:"):
                try:
                    meta["finish"] = json.loads(line[len("d:"):])
                except json.JSONDecodeError:
                    meta["finish"] = line[len("d:"):]
        return RAGResponse(
            answer="".join(answer_parts),
            raw_response={"raw": text, "meta": meta},
        )

    def _parse_sse_response(self, response: httpx.Response) -> RAGResponse:
        """Parse an SSE response containing agent_response events."""
        text = response.text
        answer_parts: list[str] = []
        current_event: str | None = None
        for line in text.splitlines():
            if not line:
                current_event = None
                continue
            if line.startswith("event:"):
                current_event = line[len("event:"):].strip()
                continue
            if line.startswith("data:"):
                data = line[len("data:"):]
                if data.startswith(" "):
                    data = data[1:]
                if current_event == "agent_response":
                    answer_parts.append(data)
        return RAGResponse(
            answer="".join(answer_parts),
            raw_response={"raw": text},
        )

    def _parse_chatbase_response(self, response: httpx.Response) -> RAGResponse:
        """Parse Chatbase streaming chunks into an answer string."""
        text = response.text or ""
        answer_parts: list[str] = []
        meta: dict[str, Any] = {}
        for line in text.splitlines():
            if not line or ":" not in line:
                continue
            prefix, payload = line.split(":", 1)
            payload = payload.lstrip()
            if prefix == "0":
                try:
                    answer_parts.append(json.loads(payload))
                except json.JSONDecodeError:
                    answer_parts.append(payload.strip("\""))
                continue
            try:
                parsed = json.loads(payload)
            except json.JSONDecodeError:
                parsed = payload
            if prefix in meta:
                existing = meta[prefix]
                if isinstance(existing, list):
                    existing.append(parsed)
                else:
                    meta[prefix] = [existing, parsed]
            else:
                meta[prefix] = parsed
        return RAGResponse(
            answer="".join(answer_parts),
            raw_response={"raw": text, "meta": meta},
        )

    def retrieve(self, query: str, top_k: int = 5, **kwargs: Any) -> list[RetrievedDocument]:
        """Retrieve documents without generating a response.

        Args:
            query: The query string.
            top_k: Number of documents to retrieve.
            **kwargs: Additional parameters to pass to the service.

        Returns:
            List of retrieved documents.
        """
        url = f"{self.service_url}{self.retrieve_endpoint}"
        payload = {"query": query, "top_k": top_k, **kwargs}

        response, error = self._request_with_retries("POST", url, json=payload)
        if not response:
            logger.warning("RAG retrieve failed: %s", error.get("error"))
            return []
        data = response.json()
        return self._parse_documents(data.get("documents", []))

    def ingest(self, content: str, metadata: dict[str, Any] | None = None) -> bool:
        """Ingest a document into the RAG service.

        Args:
            content: Document content to ingest.
            metadata: Optional metadata for the document.

        Returns:
            True if ingestion was successful.
        """
        url = f"{self.service_url}{self.ingest_endpoint}"
        payload = {"content": content, "metadata": metadata or {}}

        response, error = self._request_with_retries("POST", url, json=payload)
        if not response:
            logger.warning("RAG ingest failed: %s", error.get("error"))
            return False
        return True

    def _parse_response(self, data: dict[str, Any]) -> RAGResponse:
        """Parse a RAG service response into a RAGResponse object."""
        answer = data.get("answer", data.get("response", ""))
        docs = self._parse_documents(data.get("documents", data.get("sources", [])))

        return RAGResponse(
            answer=answer,
            retrieved_docs=docs,
            raw_response=data,
        )

    def _parse_documents(self, docs: list[dict[str, Any]]) -> list[RetrievedDocument]:
        """Parse document data into RetrievedDocument objects."""
        result = []
        for doc in docs:
            result.append(
                RetrievedDocument(
                    content=doc.get("content", doc.get("text", "")),
                    score=doc.get("score", doc.get("similarity", 0.0)),
                    metadata=doc.get("metadata", {}),
                )
            )
        return result

    def close(self) -> None:
        """Close the HTTP client."""
        self._client.close()

    def __enter__(self) -> "RAGClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()




class MockRAGClient(RAGClient):
    """Mock RAG client for testing without a running service."""

    def __init__(self, **kwargs: Any) -> None:
        """Initialize the mock client (ignores service URL)."""
        super().__init__(**kwargs)
        self._mock_docs: list[dict[str, Any]] = []
        self._mock_responses: dict[str, str] = {}
        self.last_query_kwargs: dict[str, Any] = {}

    def add_mock_document(self, content: str, metadata: dict[str, Any] | None = None) -> None:
        """Add a mock document to be returned in retrieval."""
        self._mock_docs.append({
            "content": content,
            "metadata": metadata or {},
            "score": 0.9,
        })

    def set_mock_response(self, query: str, response: str) -> None:
        """Set a mock response for a specific query."""
        self._mock_responses[query] = response

    def query(self, query: str, **kwargs: Any) -> RAGResponse:
        """Return a mock response."""
        self.last_query_kwargs = dict(kwargs)
        answer = self._mock_responses.get(
            query,
            f"Mock response for: {query}",
        )
        docs = [
            RetrievedDocument(
                content=d["content"],
                score=d.get("score", 0.9),
                metadata=d.get("metadata", {}),
            )
            for d in self._mock_docs
        ]
        return RAGResponse(
            answer=answer,
            retrieved_docs=docs,
            raw_response={"mock": True},
        )

    def retrieve(self, query: str, top_k: int = 5, **kwargs: Any) -> list[RetrievedDocument]:
        """Return mock documents."""
        docs = self._mock_docs[:top_k]
        return [
            RetrievedDocument(
                content=d["content"],
                score=d.get("score", 0.9),
                metadata=d.get("metadata", {}),
            )
            for d in docs
        ]

    def ingest(self, content: str, metadata: dict[str, Any] | None = None) -> bool:
        """Mock ingest always succeeds."""
        self.add_mock_document(content, metadata)
        return True
