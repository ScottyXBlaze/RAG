"""HTTP API for searching and answering questions with the local RAG index."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import TYPE_CHECKING

from .search import Search

if TYPE_CHECKING:
    from .answer import Answer


LOGGER = logging.getLogger(__name__)
MAX_REQUEST_BYTES = 1_048_576
MAX_RESULTS = 100


class ApiError(Exception):
    """Error raised for an invalid or unavailable API request."""

    def __init__(self, status: int, message: str) -> None:
        """
        Create an API error with an HTTP status and message.

        Args:
            status (int): The HTTP status code to return.
            message (str): The error message to include in the response.
        """
        super().__init__(message)
        self.status = status


class LocalApi:
    """Handle API requests using the local search and answer services."""

    def __init__(
        self,
        search: Search | None = None,
        answer_factory: Callable[[], Answer] | None = None,
    ) -> None:
        """
        Initialize the API services.

        Args:
            search (Search | None): The search service to use, if provided.
            answer_factory (Callable[[], Answer] | None): A function that
                creates the answer service when it is first needed.
        """
        self._search = search if search is not None else Search()
        self._answer_factory = answer_factory
        self._answer: Answer | None = None

    def handle(
        self,
        method: str,
        path: str,
        payload: dict[str, object] | None = None,
    ) -> tuple[int, dict[str, object]]:
        """
        Process a health, search, or answer request.

        Args:
            method (str): The HTTP method.
            path (str): The request endpoint path.
            payload (dict[str, object] | None): The decoded JSON request body.
        Returns:
            tuple[int, dict[str, object]]: The HTTP status and response body.
        Raises:
            ApiError: If the endpoint, method, or request is invalid, or the
                search index is unavailable.
        """
        if path == "/health":
            if method != "GET":
                raise ApiError(405, "Use GET for this endpoint.")
            return 200, {"status": "ok"}

        if path not in ("/search", "/answer"):
            raise ApiError(404, "Endpoint not found.")
        if method != "POST":
            raise ApiError(405, "Use POST for this endpoint.")

        query, k, semantic, hybrid = self._parse_query(payload)
        try:
            sources = self._search.search_query(
                query, k, semantic, hybrid
            )
        except SystemExit as error:
            raise ApiError(
                503,
                "Search index unavailable. Run the index command first.",
            ) from error

        serialized_sources = [
            source.model_dump(mode="json") for source in sources
        ]
        if path == "/search":
            return 200, {"results": serialized_sources}

        answer = self._get_answer().answer_query(query, sources)
        return 200, {
            "answer": answer,
            "sources": serialized_sources,
        }

    @staticmethod
    def _parse_query(
        payload: dict[str, object] | None,
    ) -> tuple[str, int, bool, bool]:
        """
        Validate and extract search options from a request body.

        Args:
            payload (dict[str, object] | None): The decoded JSON request body.
        Returns:
            tuple[str, int, bool, bool]: The query, result count, semantic
                option, and hybrid option.
        Raises:
            ApiError: If the body contains missing, unexpected, or invalid
                fields.
        """
        if payload is None:
            raise ApiError(400, "A JSON request body is required.")

        allowed_fields = {"query", "k", "semantic", "hybrid"}
        unexpected_fields = set(payload) - allowed_fields
        if unexpected_fields:
            fields = ", ".join(sorted(unexpected_fields))
            raise ApiError(400, f"Unexpected request field(s): {fields}.")

        query = payload.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ApiError(400, "'query' must be a non-empty string.")

        k = payload.get("k", 5)
        if type(k) is not int or not 1 <= k <= MAX_RESULTS:
            raise ApiError(
                400, f"'k' must be an integer between 1 and {MAX_RESULTS}."
            )

        semantic = payload.get("semantic", False)
        hybrid = payload.get("hybrid", False)
        if type(semantic) is not bool or type(hybrid) is not bool:
            raise ApiError(400, "'semantic' and 'hybrid' must be booleans.")
        if semantic and hybrid:
            raise ApiError(
                400, "Choose either semantic or hybrid retrieval."
            )
        return query, k, semantic, hybrid

    def _get_answer(self) -> Answer:
        """Create and return the answer service, caching it after first use."""
        if self._answer is None:
            if self._answer_factory is None:
                from .answer import Answer

                self._answer = Answer()
            else:
                self._answer = self._answer_factory()
        return self._answer


def _create_handler(
    api: LocalApi,
) -> type[BaseHTTPRequestHandler]:
    """
    Create an HTTP request handler bound to a local API instance.

    Args:
        api (LocalApi): The API instance that handles incoming requests.
    Returns:
        type[BaseHTTPRequestHandler]: A request-handler class for the API.
    """
    class ApiRequestHandler(BaseHTTPRequestHandler):
        """Translate HTTP requests into calls to the local API."""

        def do_GET(self) -> None:
            """Handle a GET request."""
            self._handle_request(None)

        def do_POST(self) -> None:
            """Read and handle a JSON POST request."""
            try:
                payload = self._read_json()
            except ApiError as error:
                self._write_json(error.status, {"error": str(error)})
                return
            self._handle_request(payload)

        def _handle_request(
            self,
            payload: dict[str, object] | None,
        ) -> None:
            """
            Dispatch a request and write its JSON response.

            Args:
                payload (dict[str, object] | None): The decoded request body,
                    if the request has one.
            """
            try:
                status, response = api.handle(
                    self.command, self.path, payload
                )
            except ApiError as error:
                status, response = error.status, {"error": str(error)}
            except Exception:
                LOGGER.exception("Local API request failed.")
                status, response = 500, {"error": "Internal server error."}
            self._write_json(status, response)

        def _read_json(self) -> dict[str, object]:
            """
            Read and validate a JSON object from the request body.

            Returns:
                dict[str, object]: The decoded request body.
            Raises:
                ApiError: If the content type, length, size, or JSON body is
                    invalid.
            """
            if self.headers.get_content_type() != "application/json":
                raise ApiError(415, "Content-Type must be application/json.")

            content_length = self.headers.get("Content-Length")
            if content_length is None:
                raise ApiError(411, "Content-Length header is required.")
            try:
                length = int(content_length)
            except ValueError as error:
                raise ApiError(
                    400, "Invalid Content-Length header."
                ) from error
            if length < 0:
                raise ApiError(400, "Invalid Content-Length header.")
            if length > MAX_REQUEST_BYTES:
                raise ApiError(413, "Request body is too large.")

            body = self.rfile.read(length)
            if len(body) != length:
                raise ApiError(400, "Incomplete request body.")
            try:
                payload = json.loads(body)
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                raise ApiError(
                    400, "Request body must be valid JSON."
                ) from error
            if not isinstance(payload, dict):
                raise ApiError(400, "Request body must be a JSON object.")
            return payload

        def _write_json(
            self,
            status: int,
            payload: dict[str, object],
        ) -> None:
            """
            Write a JSON response with the given HTTP status.

            Args:
                status (int): The HTTP status code.
                payload (dict[str, object]): The response body to serialize.
            """
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return ApiRequestHandler


def create_server(
    api: LocalApi,
    port: int,
) -> HTTPServer:
    """
    Create an HTTP server bound to the local API.

    Args:
        api (LocalApi): The API instance that handles requests.
        port (int): The loopback port on which the server listens.
    Returns:
        HTTPServer: The configured local HTTP server.
    """
    return HTTPServer(
        ("127.0.0.1", port),
        _create_handler(api),
    )


def serve(port: int = 8000) -> None:
    """
    Start serving the local RAG API on the loopback interface.

    Args:
        port (int = 8000): The port on which the API listens.
    Raises:
        ValueError: If the port is outside the valid TCP port range.
    """
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("port must be an integer between 1 and 65535.")

    with create_server(LocalApi(), port) as server:
        print(f"Local RAG API listening at http://127.0.0.1:{port}")
        server.serve_forever()
