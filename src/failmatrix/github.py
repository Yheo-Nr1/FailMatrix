"""Read-only GitHub Actions evidence collection."""

import json
import os
import re
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import httpx

from failmatrix.security import Redactor

API = httpx.URL("https://api.github.com")
MAX_LOG_BYTES = 1024 * 1024
MAX_METADATA_BYTES = 8 * MAX_LOG_BYTES
MAX_TOTAL_LOG_BYTES = 10 * MAX_LOG_BYTES
MAX_PAGES = 10
FAILED = {"failure", "timed_out", "startup_failure", "action_required"}
REDIRECTS = {301, 302, 303, 307, 308}
TRANSIENT = {408, 500, 502, 503, 504}
COLLECTION_SECONDS = 180


class GitHubError(Exception):
    """An ingestion error safe to display without URLs or response bodies."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        partial: bool = False,
        rate_limited: bool = False,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.partial = partial
        self.rate_limited = rate_limited


@dataclass
class _CollectionLimits:
    deadline: float
    rate_limit_message: str | None = None


@dataclass(frozen=True)
class Target:
    repository: str
    kind: str
    number: int
    attempt: int | None = None


@dataclass
class Job:
    metadata: dict[str, Any]
    log_status: str = "not_requested"
    log: str | None = field(default=None, repr=False)
    log_scope: str = "job"


@dataclass
class Attempt:
    number: int
    metadata: dict[str, Any]
    jobs: list[Job]


@dataclass
class Run:
    metadata: dict[str, Any]
    attempts: list[Attempt]


@dataclass
class Evidence:
    target: Target
    pull_request: dict[str, Any] | None = None
    runs: list[Run] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def parse_target(value: str) -> Target:
    """Accept canonical github.com PR and run links, including attempt links."""
    try:
        url = urlsplit(value) if re.fullmatch(r"[!-~]{1,2048}", value) else None
    except ValueError:
        url = None
    if url and url.scheme == "https" and url.netloc.lower() == "github.com":
        match = re.fullmatch(
            r"/([A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?)/"
            r"([A-Za-z0-9_.-]{1,100})/(pull|actions/runs)"
            r"/([1-9][0-9]{0,18})(?:/attempts/([1-9][0-9]{0,8}))?/?",
            url.path,
        )
        if match:
            owner, repo, route, number, attempt = match.groups()
            if repo not in {".", ".."} and (route != "pull" or attempt is None):
                return Target(
                    f"{owner}/{repo}",
                    "pr" if route == "pull" else "run",
                    int(number),
                    int(attempt) if attempt else None,
                )
    raise GitHubError("Expected an HTTPS github.com pull request or Actions run URL.")


def github_token() -> str | None:
    for name in ("GH_TOKEN", "GITHUB_TOKEN"):
        token = os.environ.get(name, "").strip()
        if token:
            return token
    try:
        result = subprocess.run(
            ["gh", "auth", "token", "--hostname", "github.com"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            env={**os.environ, "GH_PROMPT_DISABLED": "1"},
        )
    except (OSError, subprocess.TimeoutExpired, UnicodeError):
        return None
    return (result.stdout.strip() or None) if result.returncode == 0 else None


def _is_api(url: httpx.URL) -> bool:
    return (
        url.scheme == "https"
        and url.host == API.host
        and url.port in {None, 443}
        and not url.userinfo
    )


def _is_log_storage(url: httpx.URL) -> bool:
    return (
        url.scheme == "https"
        and url.port in {None, 443}
        and not url.userinfo
        and url.host.endswith(
            (".blob.core.windows.net", ".actions.githubusercontent.com")
        )
    )


def _check_status(
    response: httpx.Response, *, log: bool, authenticated: bool = False
) -> None:
    status = response.status_code
    if status in {403, 429} and (
        status == 429
        or response.headers.get("x-ratelimit-remaining") == "0"
        or "retry-after" in response.headers
    ):
        wait = response.headers.get("retry-after", "")
        hint = f" Wait {wait} seconds." if re.fullmatch(r"[0-9]{1,8}", wait) else ""
        raise GitHubError(
            f"GitHub rate limit reached. Try again later.{hint}",
            partial=True,
            rate_limited=True,
        )
    if log and status in {404, 410}:
        raise GitHubError("Job logs are unavailable or expired.", status=status)
    if status == 401:
        message = (
            "GitHub rejected authentication. Check your token."
            if authenticated
            else "GitHub requires authentication for this request. "
            "Provide GH_TOKEN or sign in with gh auth login."
        )
        raise GitHubError(
            message, status=status
        )
    if status in {403, 404}:
        raise GitHubError(
            f"GitHub evidence was not accessible (HTTP {status}). "
            "Check repository access and Actions and Pull requests read permissions.",
            status=status,
        )
    if status != 200:
        raise GitHubError(
            f"GitHub returned HTTP {status}.",
            status=status,
            partial=status in TRANSIENT,
        )


class GitHubClient:
    def __init__(
        self,
        http: httpx.Client,
        token: str | None = None,
        *,
        request_budget: int | None = 300,
    ) -> None:
        self._http = http
        if token and not re.fullmatch(r"[A-Za-z0-9._~+/=-]{1,512}", token):
            raise GitHubError("GitHub credentials contain unsupported characters.")
        self._token = token
        self._redactor = Redactor(token)
        self._request_budget = request_budget
        self._limits = _CollectionLimits(time.monotonic() + COLLECTION_SECONDS)

    def baseline_reader(self) -> "GitHubClient":
        reader = GitHubClient(self._http, self._token, request_budget=80)
        reader._limits = self._limits
        return reader

    def _send(self, url: httpx.URL, headers: dict[str, str]) -> httpx.Response:
        for retry in range(3):
            if self._limits.rate_limit_message is not None:
                raise GitHubError(self._limits.rate_limit_message, partial=True)
            remaining = self._limits.deadline - time.monotonic()
            if remaining <= 0:
                raise GitHubError("GitHub collection time limit reached.", partial=True)
            if self._request_budget is not None:
                if self._request_budget <= 0:
                    raise GitHubError("GitHub request budget exhausted.", partial=True)
                self._request_budget -= 1
            timeout = {
                name: min(value, remaining) if value is not None else remaining
                for name, value in self._http.timeout.as_dict().items()
            }
            request = httpx.Request(
                "GET", url, headers=headers, extensions={"timeout": timeout}
            )
            try:
                response = self._http.send(
                    request, stream=True, follow_redirects=False, auth=None
                )
            except (
                httpx.TimeoutException,
                httpx.NetworkError,
                httpx.RemoteProtocolError,
            ):
                if retry == 2:
                    raise GitHubError(
                        "GitHub or its log storage could not be reached after retries.",
                        partial=True,
                    ) from None
                time.sleep(
                    min(
                        0.2 * (retry + 1),
                        max(0, self._limits.deadline - time.monotonic()),
                    )
                )
                continue
            delay = response.headers.get("retry-after", "")
            if (
                response.status_code not in TRANSIENT
                or retry == 2
                or (delay and not re.fullmatch(r"[0-2]", delay))
            ):
                return response
            response.close()
            pause = float(delay) if delay else 0.2 * (retry + 1)
            time.sleep(min(pause, max(0, self._limits.deadline - time.monotonic())))
        raise AssertionError("Retry loop must return or raise.")

    @contextmanager
    def _response(
        self, url: httpx.URL, *, log: bool = False, step: bool = False
    ) -> Iterator[httpx.Response]:
        use_api = True
        try:
            for _ in range(6):
                use_api = use_api and _is_api(url)
                if not use_api and not (log and (_is_log_storage(url) or _is_api(url))):
                    raise GitHubError(
                        "GitHub returned an untrusted redirect or pagination URL."
                    )
                headers = {"Accept-Encoding": "identity"}
                if use_api:
                    headers.update(
                        {
                            "Accept": "application/vnd.github+json",
                            "User-Agent": "FailMatrix",
                            "X-GitHub-Api-Version": "2026-03-10"
                            if step
                            else "2022-11-28",
                        }
                    )
                    if self._token:
                        headers["Authorization"] = f"Bearer {self._token}"
                response = self._send(url, headers)
                try:
                    if (
                        response.status_code in REDIRECTS
                        and "location" in response.headers
                    ):
                        url = self._linked_url(url, response.headers["location"])
                        continue
                    try:
                        _check_status(
                            response, log=log, authenticated=self._token is not None
                        )
                    except GitHubError as error:
                        if error.rate_limited and use_api:
                            self._limits.rate_limit_message = str(error)
                        raise
                    yield response
                    return
                finally:
                    response.close()
        except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError):
            raise GitHubError(
                "GitHub response stream was interrupted.", partial=True
            ) from None
        except (httpx.HTTPError, httpx.InvalidURL, UnicodeError):
            raise GitHubError(
                "GitHub or its log storage could not be reached."
            ) from None
        raise GitHubError("GitHub returned too many redirects.")

    @staticmethod
    def _linked_url(base: httpx.URL, value: str) -> httpx.URL:
        if not re.fullmatch(r"[!-~]{1,8192}", value) or "\\" in value:
            raise GitHubError("GitHub returned an invalid redirect or pagination URL.")
        try:
            return base.join(value)
        except (ValueError, httpx.InvalidURL):
            raise GitHubError(
                "GitHub returned an invalid redirect or pagination URL."
            ) from None

    @staticmethod
    def _chunks(response: httpx.Response) -> Iterator[bytes]:
        if response.is_stream_consumed:
            yield response.content
        else:
            yield from response.iter_raw()

    def _page(self, url: httpx.URL) -> tuple[dict[str, Any], httpx.URL | None]:
        deadline = min(time.monotonic() + 30, self._limits.deadline)
        with self._response(url) as response:
            if (
                response.headers.get("content-encoding", "identity").lower()
                != "identity"
            ):
                raise GitHubError("GitHub returned unsupported metadata encoding.")
            data = bytearray()
            for chunk in self._chunks(response):
                if time.monotonic() > deadline:
                    raise GitHubError(
                        "GitHub metadata download timed out.", partial=True
                    )
                if len(data) + len(chunk) > MAX_METADATA_BYTES:
                    raise GitHubError(
                        "GitHub metadata exceeded the response size limit."
                    )
                data.extend(chunk)
            try:
                payload = json.loads(data)
                if not isinstance(payload, dict):
                    raise ValueError
                payload = self._redactor.data(payload)
            except (ValueError, RecursionError):
                raise GitHubError("GitHub returned invalid metadata.") from None
            next_link = response.links.get("next")
            next_url = (
                self._linked_url(response.url, next_link["url"]) if next_link else None
            )
            return payload, next_url

    def _get(self, path: str) -> dict[str, Any]:
        return self._page(API.join(path))[0]

    @staticmethod
    def _items(payload: dict[str, Any], key: str) -> list[dict[str, Any]]:
        items = payload.get(key)
        if not isinstance(items, list) or any(
            not isinstance(item, dict) for item in items
        ):
            raise GitHubError("GitHub returned an invalid evidence listing.")
        return items

    def baseline_runs(self, repository: str, branch: str, sha: str) -> list[Run]:
        path = f"/repos/{repository}/actions/runs"
        url = API.join(path).copy_merge_params(
            {"branch": branch, "head_sha": sha, "event": "push", "per_page": 10}
        )
        runs = {}
        for _ in range(3):
            payload, next_url = self._page(url)
            total = payload.get("total_count", 0)
            if not isinstance(total, int):
                raise GitHubError("GitHub returned an invalid baseline run count.")
            if total > 30:
                break
            for item in self._items(payload, "workflow_runs"):
                if (
                    item.get("head_sha") == sha
                    and item.get("head_branch") == branch
                    and item.get("event") == "push"
                ):
                    runs[item["id"]] = Run(item, [])
            if next_url is None:
                return list(runs.values())
            url = next_url
        raise GitHubError("Baseline run listing exceeded thirty runs.")

    def workflow_blob(self, repository: str, path: str, sha: str) -> str | None:
        if not re.fullmatch(r"\.github/workflows/[\w.-]+\.ya?ml", path):
            return None
        url = API.join(f"/repos/{repository}/contents/{path}").copy_merge_params(
            {"ref": sha}
        )
        payload, _ = self._page(url)
        return payload.get("sha") if payload.get("type") == "file" else None

    def merge_parents(self, repository: str, sha: str) -> tuple[str, ...]:
        payload = self._get(f"/repos/{repository}/commits/{sha}")
        parents = []
        for item in self._items(payload, "parents"):
            parent = item.get("sha")
            if not isinstance(parent, str):
                raise GitHubError("GitHub returned invalid merge parents.")
            parents.append(parent)
        return tuple(parents)

    def baseline_attempts(self, repository: str, run: Run) -> list[Attempt]:
        latest = run.metadata.get("run_attempt")
        if not isinstance(latest, int) or not 1 <= latest <= 3:
            raise GitHubError(
                "Baseline run has missing attempt metadata or exceeds three attempts."
            )
        root = f"/repos/{repository}/actions/runs/{run.metadata['id']}"
        attempts = []
        for number in range(1, latest + 1):
            path = f"{root}/attempts/{number}"
            metadata = run.metadata if number == latest else self._get(path)
            notes: list[str] = []
            jobs = [Job(item) for item in self._list(f"{path}/jobs", "jobs", notes)]
            if notes:
                raise GitHubError("Baseline job listing was incomplete.")
            attempts.append(Attempt(number, metadata, jobs))
        return attempts

    def baseline_log(
        self, repository: str, job_id: int, limit: int
    ) -> tuple[bytes, str]:
        raw, status = self._log(
            f"/repos/{repository}/actions/jobs/{job_id}/logs", limit
        )
        return raw, status

    def log_text(self, raw: bytes, status: str = "downloaded") -> str:
        if status == "unsupported_content" or b"\0" in raw:
            return ""
        if status in {"truncated", "timed_out", "interrupted"} and not raw.endswith(
            b"\n"
        ):
            end = raw.rfind(b"\n")
            raw = raw[: end + 1]
        return self._redactor.text(raw.decode("utf-8", errors="replace"))

    def _list(
        self, path: str, key: str, notes: list[str], **params: str
    ) -> Iterator[dict[str, Any]]:
        url = API.join(path).copy_merge_params({"per_page": 100, **params})
        for _ in range(MAX_PAGES):
            payload, next_url = self._page(url)
            yield from self._items(payload, key)
            if next_url is None:
                total = payload.get("total_count", 0)
                if not isinstance(total, int):
                    raise GitHubError("GitHub returned an invalid evidence count.")
                if total >= 1000:
                    notes.append(f"GitHub may have capped the {key} listing.")
                return
            url = next_url
        notes.append(f"Stopped listing {key} after {MAX_PAGES} pages.")

    def _log(
        self, path: str, limit: int, *, prefer_step: bool = False, step: bool = False
    ) -> tuple[bytes, str]:
        limit = min(limit, MAX_LOG_BYTES)
        if limit <= 0:
            return b"", "budget_exhausted"
        deadline = min(time.monotonic() + 30, self._limits.deadline)
        with self._response(API.join(path), log=True, step=step) as response:
            if (
                response.headers.get("content-encoding", "identity").lower()
                != "identity"
            ):
                return b"", "unsupported_encoding"
            header = response.headers.get("content-length", "")
            size = int(header) if re.fullmatch(r"[0-9]{1,16}", header) else None
            if prefer_step and size is not None and size > limit:
                return b"", "use_failed_step"
            data = bytearray()
            try:
                chunks = self._chunks(response)
                for chunk in chunks:
                    remaining = limit - len(data)
                    data.extend(chunk[:remaining])
                    if time.monotonic() > deadline:
                        return bytes(data), "timed_out"
                    if len(data) == limit:
                        if b"\0" in data:
                            return bytes(data), "unsupported_content"
                        if len(chunk) > remaining:
                            return bytes(data), "truncated"
                        if size is not None:
                            complete = size == limit
                        else:
                            # At the cap, distinguish EOF from one more chunk.
                            complete = next(chunks, None) is None
                            if time.monotonic() > deadline:
                                return bytes(data), "timed_out"
                        return bytes(data), "downloaded" if complete else "truncated"
            except (
                httpx.TimeoutException,
                httpx.NetworkError,
                httpx.RemoteProtocolError,
            ):
                return bytes(data), "interrupted"
            if b"\0" in data:
                return bytes(data), "unsupported_content"
            return bytes(data), "downloaded"

    def _job_log(self, root: str, job: Job, limit: int) -> tuple[bytes, str]:
        path = f"{root}/actions/jobs/{job.metadata['id']}"
        failed_steps = [
            item["number"]
            for item in job.metadata.get("steps") or []
            if item.get("conclusion") in FAILED
            and isinstance(item.get("number"), int)
            and item["number"] > 0
        ]
        raw, status = self._log(
            f"{path}/logs", limit, prefer_step=len(failed_steps) == 1
        )
        if status != "use_failed_step":
            return raw, status
        try:
            raw, status = self._log(
                f"{path}/steps/{failed_steps[0]}/logs", limit, step=True
            )
        except GitHubError as error:
            if error.status not in {400, 403, 404, 410}:
                raise
        else:
            job.log_scope = "failed_step"
            return raw, status
        return self._log(f"{path}/logs", limit)

    def collect(self, target: Target) -> Evidence:
        try:
            return self._collect(target)
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
            raise GitHubError("GitHub returned unexpected evidence metadata.") from None

    def _collect(self, target: Target) -> Evidence:
        evidence = Evidence(target)
        root = f"/repos/{target.repository}"
        if target.kind == "run":
            runs = [self._get(f"{root}/actions/runs/{target.number}")]
            refs = {ref["number"] for ref in runs[0].get("pull_requests") or []}
            if len(refs) == 1:
                try:
                    evidence.pull_request = self._get(f"{root}/pulls/{refs.pop()}")
                except GitHubError as error:
                    if not error.partial and error.status not in {403, 404}:
                        raise
                    evidence.notes.append(f"Associated PR: {error}")
        else:
            pr = self._get(f"{root}/pulls/{target.number}")
            evidence.pull_request = pr
            runs = self._pr_runs(root, pr, evidence)
            if not runs:
                evidence.notes.append(
                    "No associated workflow runs were found for the current PR."
                )
        if evidence.pull_request is not None:
            for branch in ("head", "base"):
                if not isinstance(evidence.pull_request[branch]["sha"], str):
                    raise GitHubError(
                        "GitHub did not provide the PR head and base SHAs."
                    )
        remaining = MAX_TOTAL_LOG_BYTES
        for metadata in runs:
            run = Run(metadata, [])
            evidence.runs.append(run)
            latest = metadata["run_attempt"]
            if target.attempt is not None and target.attempt > latest:
                raise GitHubError("The requested workflow attempt does not exist.")
            if metadata["status"] != "completed":
                evidence.notes.append(
                    f"Run {metadata['id']} is incomplete; evidence may change."
                )
            attempts = [target.attempt] if target.attempt else range(1, latest + 1)
            run_path = f"{root}/actions/runs/{metadata['id']}"
            for number in attempts:
                path = f"{run_path}/attempts/{number}"
                jobs: list[dict[str, Any]] = []
                try:
                    attempt_metadata = metadata if number == latest else self._get(path)
                    jobs.extend(self._list(f"{path}/jobs", "jobs", evidence.notes))
                except GitHubError as error:
                    if not error.partial and error.status not in {403, 404, 410}:
                        raise
                    evidence.notes.append(
                        f"Run {metadata['id']} attempt {number}: {error}"
                    )
                    if not jobs:
                        continue
                attempt = Attempt(number, attempt_metadata, [])
                run.attempts.append(attempt)
                if not jobs and attempt_metadata.get("conclusion") in FAILED:
                    conclusion = attempt_metadata["conclusion"]
                    evidence.notes.append(
                        f"Run {metadata['id']} attempt {number}: GitHub reports "
                        f"{conclusion} and listed no jobs."
                    )
                for item in jobs:
                    job = Job(item)
                    attempt.jobs.append(job)
                    if (
                        item["status"] != "completed"
                        or item["conclusion"] not in FAILED
                    ):
                        continue
                    if remaining <= 0:
                        job.log_status = "budget_exhausted"
                        continue
                    try:
                        raw, job.log_status = self._job_log(
                            root, job, min(MAX_LOG_BYTES, remaining)
                        )
                    except GitHubError as error:
                        if not error.partial and error.status not in {
                            401,
                            403,
                            404,
                            410,
                        }:
                            raise
                        job.log_status = "unavailable"
                        evidence.notes.append(f"Job {item['id']}: {error}")
                        continue
                    remaining -= len(raw)
                    job.log = self.log_text(raw, job.log_status)
        return evidence

    def _pr_runs(
        self, root: str, pr: dict[str, Any], evidence: Evidence
    ) -> list[dict[str, Any]]:
        # The base repository owns pull_request runs even when the head is a fork.
        # The merge SHA can differ from the head SHA for merge-ref executions.
        head = pr["head"]["sha"]
        merge = pr.get("merge_commit_sha")
        matches = {}
        for sha in dict.fromkeys(sha for sha in (head, merge) if sha):
            page_runs: list[dict[str, Any]] = []
            try:
                page_runs.extend(
                    self._list(
                        f"{root}/actions/runs",
                        "workflow_runs",
                        evidence.notes,
                        head_sha=sha,
                    )
                )
            except GitHubError as error:
                if not error.partial:
                    raise
                evidence.notes.append(f"Workflow discovery for {sha}: {error}")
            for run in page_runs:
                if run.get("head_sha") != sha:
                    continue
                refs = run.get("pull_requests") or []
                if refs:
                    associated = any(ref.get("number") == pr["number"] for ref in refs)
                else:
                    associated = run["event"] in {
                        "pull_request",
                        "pull_request_target",
                    }
                    fork = pr["head"].get("repo")
                    run_head = run.get("head_repository")
                    if fork and run_head and sha == head:
                        associated = associated and fork["id"] == run_head["id"]
                    head_ref = pr["head"].get("ref")
                    run_ref = run.get("head_branch")
                    if head_ref and run_ref and sha == head:
                        associated = associated and head_ref == run_ref
                if associated:
                    matches[run["id"]] = run
        return list(matches.values())
