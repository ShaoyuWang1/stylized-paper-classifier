import json
import time
from pathlib import Path

import pytest

import stylized_papers.download.ms_source_v2 as ms_source_v2
from stylized_papers.download.ms_source_v2 import (
    MS_IDENTITY,
    MSOM_IDENTITY,
    POMS_IDENTITY,
    TERMINAL_FAILURE_REASONS,
    DetailIdentity,
    DownloadOutcome,
    SearchCandidate,
    SearchResultsTimeout,
    exact_candidate_hrefs,
    journal_matches,
    normalize_doi,
    normalize_title,
    validate_detail_identity,
)


TARGET_DOI = "10.1287/mnsc.2014.1938"
TARGET_TITLE = (
    "Dynamic Bargaining in a Supply Chain with Asymmetric Demand Information"
)


def test_downloader_dir_resolves_to_sibling_project_after_package_move():
    assert ms_source_v2._DOWNLOADER_DIR == (
        Path(__file__).resolve().parents[2] / "paper-downloader"
    )


@pytest.fixture(autouse=True)
def _use_synthetic_crossref_contact(monkeypatch):
    monkeypatch.setenv("CROSSREF_EMAIL", "crossref-tests@example.invalid")
    monkeypatch.delenv("UNPAYWALL_EMAIL", raising=False)


def _crossref_response(status_code=200, *, headers=None, payload=None):
    response = ms_source_v2.requests.Response()
    response.status_code = status_code
    response.headers.update(headers or {})
    response.url = "https://api.crossref.org/works"
    response.request = ms_source_v2.requests.Request(
        "GET", response.url
    ).prepare()
    if payload is None:
        payload = {
            "message": {
                "items": [
                    {
                        "DOI": "10.1287/test.1",
                        "title": ["Fetched paper"],
                        "abstract": "<jats:p>Fetched abstract</jats:p>",
                    }
                ]
            }
        }
    response._content = json.dumps(payload).encode("utf-8")
    return response


def _script_crossref(monkeypatch, outcomes):
    pending = list(outcomes)
    calls = []
    sleeps = []

    def get(url, **kwargs):
        calls.append((url, kwargs))
        outcome = pending.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(ms_source_v2.requests, "get", get)
    monkeypatch.setattr(time, "sleep", sleeps.append)
    return calls, sleeps


def test_fetch_papers_retries_429_retry_after_then_succeeds(monkeypatch):
    calls, sleeps = _script_crossref(
        monkeypatch,
        [
            _crossref_response(429, headers={"Retry-After": "3"}),
            _crossref_response(),
        ],
    )

    papers = ms_source_v2.fetch_papers(2026, 1, "1523-4614")

    assert papers == [
        {
            "doi": "10.1287/test.1",
            "title": "Fetched paper",
            "abstract": "Fetched abstract",
        }
    ]
    assert len(calls) == 2
    assert sleeps == [3.0]


def test_fetch_papers_caps_large_retry_after_before_success(monkeypatch):
    calls, sleeps = _script_crossref(
        monkeypatch,
        [
            _crossref_response(429, headers={"Retry-After": "120"}),
            _crossref_response(),
        ],
    )

    ms_source_v2.fetch_papers(2026, 1, "1523-4614")

    assert len(calls) == 2
    assert sleeps == [30.0]


def test_fetch_papers_honors_http_date_retry_after(monkeypatch):
    calls, sleeps = _script_crossref(
        monkeypatch,
        [
            _crossref_response(
                429,
                headers={"Retry-After": "Wed, 21 Oct 2099 07:28:00 GMT"},
            ),
            _crossref_response(),
        ],
    )

    ms_source_v2.fetch_papers(2026, 1, "1523-4614")

    assert len(calls) == 2
    assert sleeps == [30.0]


def test_fetch_papers_429_without_valid_retry_after_uses_backoff_then_succeeds(
    monkeypatch,
):
    calls, sleeps = _script_crossref(
        monkeypatch,
        [
            _crossref_response(429),
            _crossref_response(429, headers={"Retry-After": "invalid"}),
            _crossref_response(),
        ],
    )

    ms_source_v2.fetch_papers(2026, 1, "1523-4614")

    assert len(calls) == 3
    assert sleeps == [1.0, 2.0]


def test_fetch_papers_429_exhausts_four_attempts_and_raises_final_response(
    monkeypatch,
):
    responses = [
        _crossref_response(429),
        _crossref_response(429, headers={"Retry-After": "invalid"}),
        _crossref_response(429, headers={"Retry-After": "-1"}),
        _crossref_response(429),
    ]
    calls, sleeps = _script_crossref(monkeypatch, responses)

    with pytest.raises(ms_source_v2.requests.HTTPError) as captured:
        ms_source_v2.fetch_papers(2026, 1, "1523-4614")

    assert captured.value.response is responses[-1]
    assert len(calls) == 4
    assert sleeps == [1.0, 2.0, 4.0]


def _transient_crossref_failure(failure_kind):
    if failure_kind == "500":
        return _crossref_response(500)
    if failure_kind == "timeout":
        return ms_source_v2.requests.Timeout("timed out")
    return ms_source_v2.requests.ConnectionError("disconnected")


@pytest.mark.parametrize("failure_kind", ["500", "timeout", "connection"])
def test_fetch_papers_retries_transient_http_and_transport_failures(
    monkeypatch, failure_kind
):
    calls, sleeps = _script_crossref(
        monkeypatch,
        [_transient_crossref_failure(failure_kind), _crossref_response()],
    )

    papers = ms_source_v2.fetch_papers(2026, 1, "1523-4614")

    assert papers[0]["doi"] == "10.1287/test.1"
    assert len(calls) == 2
    assert sleeps == [1.0]


@pytest.mark.parametrize(
    ("failure_kind", "error_type"),
    [
        ("500", ms_source_v2.requests.HTTPError),
        ("timeout", ms_source_v2.requests.Timeout),
        ("connection", ms_source_v2.requests.ConnectionError),
    ],
)
def test_fetch_papers_transient_failures_exhaust_after_four_attempts(
    monkeypatch, failure_kind, error_type
):
    failures = [
        _transient_crossref_failure(failure_kind) for _ in range(4)
    ]
    calls, sleeps = _script_crossref(monkeypatch, failures)

    with pytest.raises(error_type) as captured:
        ms_source_v2.fetch_papers(2026, 1, "1523-4614")

    if failure_kind == "500":
        assert captured.value.response is failures[-1]
    assert len(calls) == 4
    assert sleeps == [1.0, 2.0, 4.0]


def test_fetch_papers_non_retryable_4xx_raises_immediately(monkeypatch):
    response = _crossref_response(404)
    calls, sleeps = _script_crossref(
        monkeypatch, [response, _crossref_response()]
    )

    with pytest.raises(ms_source_v2.requests.HTTPError) as captured:
        ms_source_v2.fetch_papers(2026, 1, "1523-4614")

    assert captured.value.response is response
    assert len(calls) == 1
    assert sleeps == []


@pytest.mark.parametrize(
    ("payload", "error_type"),
    [
        ({"message": {}}, KeyError),
        ({"unexpected": "shape"}, KeyError),
    ],
)
def test_fetch_papers_does_not_retry_success_payload_schema_errors(
    monkeypatch, payload, error_type
):
    calls, sleeps = _script_crossref(
        monkeypatch,
        [_crossref_response(payload=payload), _crossref_response()],
    )

    with pytest.raises(error_type):
        ms_source_v2.fetch_papers(2026, 1, "1523-4614")

    assert len(calls) == 1
    assert sleeps == []


def test_fetch_papers_does_not_retry_invalid_json(monkeypatch):
    response = _crossref_response()
    response._content = b"not json"
    calls, sleeps = _script_crossref(
        monkeypatch, [response, _crossref_response()]
    )

    with pytest.raises(ValueError):
        ms_source_v2.fetch_papers(2026, 1, "1523-4614")

    assert len(calls) == 1
    assert sleeps == []


@pytest.mark.parametrize("email_variable", ["CROSSREF_EMAIL", "UNPAYWALL_EMAIL"])
def test_fetch_papers_uses_configured_contact_for_crossref_polite_pool(
    monkeypatch, email_variable
):
    contact = "crossref-tests@example.invalid"
    monkeypatch.delenv("CROSSREF_EMAIL", raising=False)
    monkeypatch.delenv("UNPAYWALL_EMAIL", raising=False)
    monkeypatch.setenv(email_variable, contact)
    calls, sleeps = _script_crossref(monkeypatch, [_crossref_response()])

    ms_source_v2.fetch_papers(2026, 1, "1523-4614")

    _, kwargs = calls[0]
    assert kwargs["params"]["mailto"] == contact
    assert kwargs["params"]["mailto"].strip()
    assert kwargs["headers"]["User-Agent"] == (
        f"stylized-classifier/2.0 (mailto:{contact})"
    )
    assert sleeps == []


def test_fuzzy_or_cited_doi_results_are_not_exact_candidates():
    candidates = [
        SearchCandidate(
            "Broadband magnetic resonance spectroscopy in MnScS.",
            "/wrong",
            "Scientific Reports; references DOI 10.1287/mnsc.2014.1938",
            "Academic Journal",
        )
    ]

    assert exact_candidate_hrefs(candidates, TARGET_DOI, TARGET_TITLE) == []


def test_exact_title_prefers_ms_record_then_keeps_manuscript_fallback():
    candidates = [
        SearchCandidate(
            "Marketplace or Reseller?",
            "/working-paper",
            "INSEAD Working Papers Collection",
            "Working Paper",
        ),
        SearchCandidate(
            "Marketplace or Reseller?",
            "/journal",
            "Management Science (INFORMS), Jan2015",
            "Peer reviewed Academic Journal",
        ),
    ]

    assert exact_candidate_hrefs(
        candidates, "10.1287/mnsc.2014.2042", "Marketplace or Reseller?"
    ) == ["/journal", "/working-paper"]


def test_exact_title_from_explicit_other_journal_is_rejected():
    candidates = [
        SearchCandidate(
            TARGET_TITLE,
            "/wrong-journal",
            "Scientific Reports, 2026",
            "Peer reviewed Academic Journal",
        )
    ]

    assert exact_candidate_hrefs(candidates, TARGET_DOI, TARGET_TITLE) == []


def test_normalization_is_exact_but_ignores_formatting_noise():
    assert normalize_title("  Marketplace—or Reseller? ") == normalize_title(
        "Marketplace or Reseller."
    )
    assert normalize_doi("https://doi.org/10.1287/MNSC.2014.2042.") == (
        "10.1287/mnsc.2014.2042"
    )


def test_title_normalization_strips_html_and_jats_markup_without_losing_text():
    assert normalize_title("<i>K</i>-Center") == normalize_title("K-Center")
    assert normalize_title("<scp>Tail-GAN</scp>") == normalize_title("Tail-GAN")
    assert normalize_title("x<sub>i</sub>") == normalize_title("xi")
    assert normalize_title(
        "&lt;i&gt;K&lt;/i&gt;-Center &amp; Café"
    ) == normalize_title("K-Center & Cafe\u0301")


def test_exact_candidate_matches_plain_title_to_tagged_crossref_title():
    candidates = [
        SearchCandidate(
            "K-Center Pricing",
            "/target",
            "Management Science (INFORMS)",
            "Academic Journal",
        )
    ]

    assert exact_candidate_hrefs(
        candidates,
        "10.1287/mnsc.2026.1234",
        "<i>K</i>-Center Pricing",
    ) == ["/target"]


def test_detail_identity_matches_plain_title_to_tagged_crossref_title():
    detail = DetailIdentity(
        "Tail-GAN and xi",
        "10.1287/mnsc.2026.1234",
        "Management Science (INFORMS)",
        "1526-5501",
        "Academic Journal",
    )

    outcome = validate_detail_identity(
        detail,
        "10.1287/mnsc.2026.1234",
        "<scp>Tail-GAN</scp> and x<sub>i</sub>",
    )

    assert outcome.success


def test_journal_verification_accepts_ms_identifiers_not_name_substrings():
    assert journal_matches("0025-1909")
    assert journal_matches("1526-5501")
    assert journal_matches("Management Science (INFORMS), Jan2015")
    assert not journal_matches(
        "International Journal of Management Science and Engineering"
    )
    assert not journal_matches("Scientific Reports")


def test_ms_qualified_prefix_accepts_observed_bibliographic_metadata():
    assert journal_matches(
        "Management Science (INFORMS), Jan2015, volume 61, issue 1, "
        "pages 184-203 (20p)",
        MS_IDENTITY,
    )


def test_msom_live_alias_accepts_observed_bibliographic_metadata():
    assert journal_matches(
        "Manufacturing & Service Operations Management (M&SOM) (INFORMS), "
        "Jan/Feb2025, volume 27, issue 1, pages 200-229 (30p)",
        MSOM_IDENTITY,
    )


def test_poms_live_alias_accepts_observed_bibliographic_metadata():
    assert journal_matches(
        "Production & Operations Management, Jan2025, page 1",
        POMS_IDENTITY,
    )


def test_journal_name_match_rejects_management_science_prefix_collisions():
    assert not journal_matches("Management Science Letters")
    assert not journal_matches("Management Science and Engineering")


def test_ms_qualified_prefix_rejects_letters_collision():
    assert not journal_matches(
        "Management Science (INFORMS) Letters", MS_IDENTITY
    )


def test_msom_qualified_prefixes_reject_letters_collision():
    collisions = (
        "Manufacturing & Service Operations Management (INFORMS) Letters",
        "Manufacturing & Service Operations Management (M&SOM) "
        "(INFORMS) Letters",
    )

    assert not any(
        journal_matches(collision, MSOM_IDENTITY)
        for collision in collisions
    )


def test_poms_qualified_prefixes_reject_letters_collision():
    collisions = (
        "Production and Operations Management (Wiley) Letters",
        "Production and Operations Management (SAGE) Letters",
        "Production & Operations Management Letters",
    )

    assert not any(
        journal_matches(collision, POMS_IDENTITY)
        for collision in collisions
    )


def test_msom_identity_accepts_exact_name_print_issn_and_eissn():
    assert journal_matches(
        "Manufacturing & Service Operations Management", MSOM_IDENTITY
    )
    assert journal_matches("1523-4614", MSOM_IDENTITY)
    assert journal_matches("1526-5498", MSOM_IDENTITY)


def test_msom_identity_rejects_prefix_collision_and_other_journal():
    assert not journal_matches(
        "Manufacturing & Service Operations Management Letters", MSOM_IDENTITY
    )
    assert not journal_matches("Management Science", MSOM_IDENTITY)


def test_msom_exact_title_with_wrong_detail_doi_is_rejected():
    detail = DetailIdentity(
        TARGET_TITLE,
        "10.9999/wrong",
        "Manufacturing & Service Operations Management",
        "1526-5498",
        "Academic Journal",
    )

    assert validate_detail_identity(
        detail,
        TARGET_DOI,
        TARGET_TITLE,
        identity=MSOM_IDENTITY,
    ) == DownloadOutcome(False, "detail_doi_mismatch", False)


def test_msom_exact_title_and_doi_with_wrong_journal_is_rejected():
    detail = DetailIdentity(
        TARGET_TITLE,
        TARGET_DOI,
        "Scientific Reports",
        "2045-2322",
        "Academic Journal",
    )

    assert validate_detail_identity(
        detail,
        TARGET_DOI,
        TARGET_TITLE,
        identity=MSOM_IDENTITY,
    ) == DownloadOutcome(False, "journal_mismatch", False)


def test_structured_detail_rejects_citations_and_explicit_other_journal():
    detail = DetailIdentity(
        title="A Different Paper",
        doi="10.9999/wrong",
        source=(
            "Scientific Reports; abstract cites "
            f"{TARGET_TITLE} and {TARGET_DOI}"
        ),
        issn="2045-2322",
        record_type="Academic Journal",
    )

    outcome = validate_detail_identity(detail, TARGET_DOI, TARGET_TITLE)

    assert outcome == DownloadOutcome(False, "detail_title_mismatch", False)


def test_structured_detail_accepts_ms_eissn_and_journal_less_manuscript():
    ms_detail = DetailIdentity(
        TARGET_TITLE,
        TARGET_DOI,
        "Management Science (INFORMS)",
        "1526-5501",
        "Academic Journal",
    )
    manuscript = DetailIdentity(
        TARGET_TITLE,
        "",
        "INSEAD Working Papers Collection",
        "",
        "Working Paper",
    )

    assert validate_detail_identity(ms_detail, TARGET_DOI, TARGET_TITLE).success
    assert validate_detail_identity(manuscript, TARGET_DOI, TARGET_TITLE).success


def test_nonmanuscript_detail_without_identity_metadata_is_transient():
    detail = DetailIdentity(
        TARGET_TITLE,
        "",
        "",
        "",
        "Academic Journal",
    )

    assert validate_detail_identity(detail, TARGET_DOI, TARGET_TITLE) == (
        DownloadOutcome(False, "detail_metadata_missing", True)
    )


def test_exact_title_manuscript_may_have_its_own_doi():
    manuscript = DetailIdentity(
        TARGET_TITLE,
        "10.2139/ssrn.1234567",
        "INSEAD Working Papers Collection",
        "",
        "Working Paper",
    )

    assert validate_detail_identity(manuscript, TARGET_DOI, TARGET_TITLE).success


class FakePage:
    def __init__(self):
        self.url = "https://example.invalid"
        self.gotos = []

    def goto(self, url):
        self.url = url
        self.gotos.append(url)

    def wait_for_load_state(self, *_args, **_kwargs):
        return None

    def wait_for_timeout(self, *_args, **_kwargs):
        return None

    def wait_for_selector(self, *_args, **_kwargs):
        return None


class FakeLoggedOutEbscoPage(FakePage):
    def __init__(self):
        super().__init__()
        self.url = ms_source_v2.EBSCO_URL

    def wait_for_selector(self, *_args, **_kwargs):
        raise TimeoutError("search input is not ready")


def test_login_rejects_ebsco_url_without_ready_search_input():
    assert not ms_source_v2.login(FakeLoggedOutEbscoPage())


class FakeDownloadButton:
    def __init__(self, *, count=1, click_error=None):
        self._count = count
        self._click_error = click_error

    @property
    def first(self):
        return self

    def count(self):
        return self._count

    def click(self, *_args, **_kwargs):
        if self._click_error is not None:
            raise self._click_error


class FakeDetailPage(FakePage):
    def __init__(self, button):
        super().__init__()
        self.button = button

    def locator(self, selector):
        assert selector == "button[data-auto='card-call-to-action-download-button']"
        return self.button


def _download_candidate_with_button(monkeypatch, button):
    page = FakeDetailPage(button)
    candidate = SearchCandidate(
        TARGET_TITLE,
        "/target",
        "Management Science (INFORMS)",
        "Academic Journal",
    )
    detail = DetailIdentity(
        TARGET_TITLE,
        TARGET_DOI,
        "Management Science (INFORMS)",
        "1526-5501",
        "Academic Journal",
    )
    monkeypatch.setattr(ms_source_v2, "_dismiss", lambda _page: False)
    monkeypatch.setattr(ms_source_v2, "_read_detail_identity", lambda *_args: detail)
    return ms_source_v2._download_candidate(
        page, candidate, TARGET_DOI, TARGET_TITLE, Path("unused.pdf")
    )


def test_missing_download_cta_is_transient_not_terminal(monkeypatch):
    outcome = _download_candidate_with_button(
        monkeypatch, FakeDownloadButton(count=0)
    )

    assert outcome == DownloadOutcome(False, "download_button_missing", True)
    assert "ebsco_pdf_not_available" not in TERMINAL_FAILURE_REASONS


def test_download_cta_timeout_is_reported_as_transient_missing_button(monkeypatch):
    outcome = _download_candidate_with_button(
        monkeypatch,
        FakeDownloadButton(click_error=TimeoutError("CTA did not appear")),
    )

    assert outcome == DownloadOutcome(False, "download_button_missing", True)


def test_msom_download_skips_fuzzy_candidate_and_uses_exact_title_fallback(
    monkeypatch,
):
    page = FakePage()
    queries = []
    opened = []
    identities = []

    def searcher(_page, query, _timeout):
        queries.append(query)
        if query == TARGET_DOI:
            return [
                SearchCandidate(
                    TARGET_TITLE,
                    "/fuzzy-journal",
                    "Manufacturing & Service Operations Management Letters",
                    "Academic Journal",
                )
            ]
        return [
            SearchCandidate(
                TARGET_TITLE,
                "/target",
                "Manufacturing & Service Operations Management (INFORMS), Jan2026",
                "Academic Journal",
            )
        ]

    def candidate_downloader(_page, candidate, *_args, identity):
        opened.append(candidate.href)
        identities.append(identity)
        return DownloadOutcome(True, "downloaded", False)

    monkeypatch.setattr(ms_source_v2, "_dismiss", lambda _page: False)
    monkeypatch.setattr(ms_source_v2, "_search_candidates", searcher)
    monkeypatch.setattr(ms_source_v2, "_download_candidate", candidate_downloader)

    outcome = ms_source_v2.download_one(
        page,
        TARGET_DOI,
        TARGET_TITLE,
        Path("unused.pdf"),
        identity=MSOM_IDENTITY,
    )

    assert outcome.success
    assert queries == [TARGET_DOI, TARGET_TITLE]
    assert opened == ["/target"]
    assert identities == [MSOM_IDENTITY]
    assert page.gotos.count(ms_source_v2.EBSCO_URL) >= 2


def test_search_timeout_is_transient_not_permanent(monkeypatch):
    page = FakePage()
    monkeypatch.setattr(ms_source_v2, "_dismiss", lambda _page: False)

    def timeout(*_args, **_kwargs):
        raise SearchResultsTimeout("not settled")

    monkeypatch.setattr(ms_source_v2, "_search_candidates", timeout)

    outcome = ms_source_v2.download_one(
        page, TARGET_DOI, TARGET_TITLE, Path("unused.pdf")
    )

    assert outcome == DownloadOutcome(False, "search_results_timeout", True)


def test_candidate_local_transient_continues_to_later_exact_candidate(monkeypatch):
    page = FakePage()
    candidates = [
        SearchCandidate(TARGET_TITLE, "/first", "Management Science", "Academic Journal"),
        SearchCandidate(TARGET_TITLE, "/second", "Working Papers", "Working Paper"),
    ]
    opened = []

    monkeypatch.setattr(ms_source_v2, "_dismiss", lambda _page: False)
    monkeypatch.setattr(
        ms_source_v2, "_search_candidates", lambda *_args, **_kwargs: candidates
    )

    def candidate_downloader(_page, candidate, *_args, **_kwargs):
        opened.append(candidate.href)
        if candidate.href == "/first":
            return DownloadOutcome(False, "detail_navigation_error", True)
        return DownloadOutcome(True, "downloaded", False)

    monkeypatch.setattr(ms_source_v2, "_download_candidate", candidate_downloader)

    outcome = ms_source_v2.download_one(
        page, TARGET_DOI, TARGET_TITLE, Path("unused.pdf")
    )

    assert outcome.success
    assert opened == ["/first", "/second"]
