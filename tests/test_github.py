from urllib.parse import parse_qs

import httpx
import pytest

from failmatrix import github
from failmatrix.github import GitHubClient, GitHubError, Target, parse_target

ROOT = "/repos/org/repo"


def run(status="completed", attempts=1, **overrides):
    return {
        "id": 10,
        "run_attempt": attempts,
        "status": status,
        "head_sha": "head",
        "event": "pull_request",
        **overrides,
    }


def job(job_id=20, conclusion="failure", status="completed"):
    return {"id": job_id, "status": status, "conclusion": conclusion}


def response(payload, **kwargs):
    return httpx.Response(200, json=payload, **kwargs)


def collect(handler, route="actions/runs/10", token=None):
    def checked(request):
        assert request.method == "GET"
        if request.url.host == "api.github.com" and request.url.path != "/final":
            assert request.headers["user-agent"] == "FailMatrix"
        return handler(request)

    with httpx.Client(transport=httpx.MockTransport(checked)) as client:
        return GitHubClient(client, token).collect(
            parse_target(f"https://github.com/org/repo/{route}")
        )


@pytest.mark.parametrize(
    ("url", "target"),
    [
        (
            "https://github.com/org/repo/pull/12?tab=checks#x",
            Target("org/repo", "pr", 12),
        ),
        ("https://github.com/org/repo/actions/runs/10/", Target("org/repo", "run", 10)),
        (
            "https://github.com/org/repo/actions/runs/10/attempts/2",
            Target("org/repo", "run", 10, 2),
        ),
    ],
)
def test_valid_target(url, target):
    assert parse_target(url) == target


@pytest.mark.parametrize(
    "url",
    [
        "http://github.com/org/repo/pull/1",
        "https://github.com.example.org/org/repo/pull/1",
        "https://token@github.com/org/repo/pull/1",
        "https://github.com:443/org/repo/pull/1",
        "https://github.com/org/../pull/1",
        "https://github.com/org/repo/pull/1/attempts/2",
        "https://github.com/org/repo/pull/0",
        "https://github.com/org/repo/issues/1",
        "https://github.com/org/repo%2fother/pull/1",
    ],
)
def test_rejects_invalid_target_without_echoing_it(url):
    with pytest.raises(GitHubError) as error:
        parse_target(url)
    assert url not in str(error.value)


def test_fork_pr_discovers_current_head_and_merge_runs_across_pages():
    pr = {
        "number": 12,
        "head": {"sha": "head", "repo": {"id": 42}},
        "base": {"sha": "base"},
        "merge_commit_sha": "merge",
    }

    def handler(request):
        path = request.url.path
        if path.endswith("/pulls/12"):
            return response(pr)
        if path.endswith("/attempts/1/jobs"):
            return response({"jobs": []})
        query = parse_qs(request.url.query.decode())
        assert path == f"{ROOT}/actions/runs"
        if query.get("page") == ["2"]:
            return response({"workflow_runs": [run()]})
        if query["head_sha"] == ["head"]:
            return response(
                {
                    "workflow_runs": [
                        run(id=11, pull_requests=[{"number": 99}]),
                        run(id=12, head_repository={"id": 99}),
                        run(id=13, event="push"),
                    ]
                },
                headers={"Link": f'<https://api.github.com{path}?page=2>; rel="next"'},
            )
        assert query["head_sha"] == ["merge"]
        return response({"workflow_runs": [run(), run(id=14, head_sha="merge")]})

    evidence = collect(handler, "pull/12")
    assert evidence.pull_request == pr
    assert [item.metadata["id"] for item in evidence.runs] == [10, 14]
    assert evidence.notes == []


def test_attempts_paginate_jobs_and_collect_only_completed_failures():
    paths = []

    def handler(request):
        path = request.url.path
        paths.append(path)
        if path.endswith("/runs/10"):
            return response(run("in_progress", 2))
        if path.endswith("/attempts/1"):
            return response(run(attempts=1))
        if path.endswith("/attempts/1/jobs"):
            if request.url.params.get("page") == "2":
                return response({"jobs": [job(21, "success")]})
            return response(
                {"jobs": [job()]},
                headers={"Link": '<?page=2>; rel="next"'},
            )
        if path.endswith("/attempts/2/jobs"):
            return response({"jobs": [job(22, None, "in_progress")]})
        assert path.endswith("/jobs/20/logs")
        return httpx.Response(200, content=b"failed")

    evidence = collect(handler)
    first, second = evidence.runs[0].attempts
    assert first.jobs[0].log == "failed"
    assert first.jobs[1].log_status == second.jobs[0].log_status == "not_requested"
    assert paths.count(f"{ROOT}/actions/runs/10/attempts/1/jobs") == 2
    assert "incomplete" in evidence.notes[0]


def test_direct_attempt_collects_linked_pr_and_only_selected_attempt():
    pr = {"number": 12, "head": {"sha": "head"}, "base": {"sha": "base"}}
    responses = {
        f"{ROOT}/actions/runs/10": run(attempts=2, pull_requests=[{"number": 12}]),
        f"{ROOT}/pulls/12": pr,
        f"{ROOT}/actions/runs/10/attempts/2/jobs": {"jobs": []},
    }
    evidence = collect(
        lambda r: response(responses[r.url.path]), "actions/runs/10/attempts/2"
    )
    assert evidence.pull_request == pr
    assert [a.number for a in evidence.runs[0].attempts] == [2]


@pytest.mark.parametrize(
    ("ending", "status", "text"),
    [
        ("eof", "downloaded", "ok\nxy"),
        ("overflow", "truncated", "ok\n"),
        ("interrupted", "interrupted", "ok\n"),
        ("late_eof", "timed_out", "ok\n"),
    ],
)
def test_chunked_log_at_byte_limit(monkeypatch, ending, status, text):
    now = 0.0
    monkeypatch.setattr(github.time, "monotonic", lambda: now)

    class Stream(httpx.SyncByteStream):
        def __iter__(self):
            nonlocal now
            yield b"ok\n"
            yield b"xy"
            if ending == "overflow":
                yield b"z\n"
                pytest.fail("reading must stop at the first evidence of overflow")
            if ending == "interrupted":
                raise httpx.ReadError("stream interrupted")
            if ending == "late_eof":
                now += 31

    def handler(request):
        return httpx.Response(200, stream=Stream())

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        reader = GitHubClient(client)
        raw, actual = reader.baseline_log("org/repo", 20, 5)
        assert raw == b"ok\nxy"
        assert actual == status
        assert reader.log_text(raw, actual) == text


@pytest.mark.parametrize(("size", "status"), [("5", "downloaded"), ("6", "truncated")])
def test_declared_log_size_needs_no_lookahead(size, status):
    class Stream(httpx.SyncByteStream):
        def __iter__(self):
            yield b"abcde"
            pytest.fail("the advertised size already resolves the boundary")

    def handler(request):
        return httpx.Response(200, headers={"Content-Length": size}, stream=Stream())

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        reader = GitHubClient(client)
        assert reader.baseline_log("org/repo", 20, 5) == (b"abcde", status)


def test_redirect_strips_credentials_and_enforces_log_budgets(monkeypatch):
    monkeypatch.setattr(github, "MAX_LOG_BYTES", 5)
    monkeypatch.setattr(github, "MAX_TOTAL_LOG_BYTES", 8)

    class Stream(httpx.SyncByteStream):
        def __iter__(self):
            yield b"abc"
            yield b"def"
            pytest.fail("ingestion must stop reading once the byte limit is reached")

    def handler(request):
        if request.url.host == "log.blob.core.windows.net":
            assert "authorization" not in request.headers
            assert "cookie" not in request.headers
            return httpx.Response(200, stream=Stream())
        assert request.headers["authorization"] == "Bearer local-token"
        if request.url.path.endswith("/runs/10"):
            return response(run())
        if request.url.path.endswith("/attempts/1/jobs"):
            return response({"jobs": [job(), job(21), job(22)]})
        assert request.url.path.endswith(("/jobs/20/logs", "/jobs/21/logs"))
        return httpx.Response(
            302,
            headers={"Location": "https://log.blob.core.windows.net/path?sig=private"},
        )

    jobs = collect(handler, token="local-token").runs[0].attempts[0].jobs
    assert [(j.log_status, j.log) for j in jobs] == [
        ("truncated", ""),
        ("truncated", ""),
        ("budget_exhausted", None),
    ]


@pytest.mark.parametrize(
    "location", ["https://evil.test/secret", "http://api.github.com/private"]
)
def test_rejects_untrusted_metadata_redirects(location):
    def handler(request):
        assert request.url.host == "api.github.com"
        return httpx.Response(302, headers={"Location": location})

    with pytest.raises(GitHubError, match="untrusted") as error:
        collect(handler, token="local-token")
    assert location not in str(error.value)


def test_ignores_auth_on_every_hop_after_leaving_api():
    def handler(request):
        if request.url.host != "api.github.com":
            assert "authorization" not in request.headers
            return httpx.Response(
                302, headers={"Location": "https://api.github.com/final"}
            )
        if request.url.path == "/final":
            assert "authorization" not in request.headers
            return httpx.Response(200, content=b"local-token")
        if request.url.path.endswith("/logs"):
            return httpx.Response(
                302,
                headers={
                    "Location": "https://results.actions.githubusercontent.com/log"
                },
            )
        if request.url.path.endswith("/jobs"):
            return response({"jobs": [job()]})
        return response(run())

    evidence = collect(handler, token="local-token")
    assert evidence.runs[0].attempts[0].jobs[0].log == "[redacted]"


@pytest.mark.parametrize("status", [403, 404, 410])
def test_unavailable_logs_preserve_other_evidence(status):
    def handler(request):
        if request.url.path.endswith("/runs/10"):
            return response(run())
        if request.url.path.endswith("/jobs"):
            return response({"jobs": [job()]})
        return httpx.Response(status, text="sensitive response")

    evidence = collect(handler)
    assert evidence.runs[0].attempts[0].jobs[0].log_status == "unavailable"
    assert "Job 20" in evidence.notes[0]
    assert "sensitive" not in evidence.notes[0]


def test_missing_jobs_on_incomplete_run_preserve_run():
    def handler(request):
        if request.url.path.endswith("/jobs"):
            return httpx.Response(404)
        return response(run("queued"))

    evidence = collect(handler)
    assert evidence.runs[0].attempts == []
    assert len(evidence.notes) == 2


@pytest.mark.parametrize(
    ("status", "headers", "message"),
    [
        (401, {}, "rejected authentication"),
        (403, {}, "read permissions"),
        (403, {"x-ratelimit-remaining": "0"}, "rate limit"),
        (429, {"Retry-After": "7"}, "Wait 7 seconds"),
    ],
)
def test_api_errors_are_actionable_and_do_not_echo_response(status, headers, message):
    with pytest.raises(GitHubError, match=message) as error:
        collect(
            lambda _: httpx.Response(status, headers=headers, text="private"),
            token="private",
        )
    assert "private" not in str(error.value)


def test_anonymous_401_suggests_credentials():
    with pytest.raises(GitHubError, match="Provide GH_TOKEN") as error:
        collect(lambda _: httpx.Response(401, text="private"))
    assert error.value.status == 401
    assert "private" not in str(error.value)


def test_rejects_foreign_pagination_url():
    def handler(request):
        assert request.url.host == "api.github.com"
        if request.url.path.endswith("/runs/10"):
            return response(run())
        return response(
            {"jobs": []}, headers={"Link": '<https://foreign.test/>; rel="next"'}
        )

    with pytest.raises(GitHubError, match="untrusted"):
        collect(handler)


def test_pagination_limit_preserves_partial_results(monkeypatch):
    monkeypatch.setattr(github, "MAX_PAGES", 1)

    def handler(request):
        if request.url.path.endswith("/runs/10"):
            return response(run())
        return response(
            {"jobs": [job(conclusion="success")]},
            headers={"Link": '<?page=2>; rel="next"'},
        )

    evidence = collect(handler)
    assert len(evidence.runs[0].attempts[0].jobs) == 1
    assert "Stopped listing jobs" in evidence.notes[0]


def test_token_precedence_and_gh_fallback(monkeypatch):
    monkeypatch.setenv("GH_TOKEN", "first")
    monkeypatch.setenv("GITHUB_TOKEN", "second")
    assert github.github_token() == "first"
    monkeypatch.delenv("GH_TOKEN")
    assert github.github_token() == "second"
    monkeypatch.delenv("GITHUB_TOKEN")

    def gh(command, **kwargs):
        assert command == ["gh", "auth", "token", "--hostname", "github.com"]
        assert kwargs["capture_output"] is True
        return github.subprocess.CompletedProcess(command, 0, stdout="third\n")

    monkeypatch.setattr(github.subprocess, "run", gh)
    assert github.github_token() == "third"


def test_missing_gh_allows_anonymous_reads(monkeypatch):
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)

    def missing(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(github.subprocess, "run", missing)
    assert github.github_token() is None
