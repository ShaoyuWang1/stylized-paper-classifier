from dataclasses import asdict, replace

from stylized_papers.tools.cache import CacheMetadata, CacheStatus, cache_status


def metadata() -> CacheMetadata:
    return CacheMetadata(
        schema_version="2.0.0",
        classifier_version="classifier-v2.0.0",
        parser_version="parser-v2.0.0",
        rubric_version="rubric-v2.0.0",
        judge_config={"model": "claude", "temperature": 0},
        input_fingerprint="fp",
    )


def test_identical_versions_and_fingerprint_are_valid():
    saved = metadata()
    assert cache_status(saved, metadata()) is CacheStatus.VALID


def test_parser_change_requires_reextract():
    assert (
        cache_status(
            replace(metadata(), parser_version="parser-v1"),
            metadata(),
        )
        is CacheStatus.REEXTRACT
    )


def test_schema_change_requires_reextract():
    assert (
        cache_status(
            replace(metadata(), schema_version="1.0.0"),
            metadata(),
        )
        is CacheStatus.REEXTRACT
    )


def test_rubric_change_requires_reclassify_only():
    assert (
        cache_status(
            replace(metadata(), rubric_version="rubric-v1"),
            metadata(),
        )
        is CacheStatus.RECLASSIFY
    )


def test_judge_config_change_requires_reclassify_only():
    assert (
        cache_status(
            replace(metadata(), judge_config={"model": "old"}),
            metadata(),
        )
        is CacheStatus.RECLASSIFY
    )


def test_input_fingerprint_change_requires_reextract():
    assert (
        cache_status(
            replace(metadata(), input_fingerprint="old"),
            metadata(),
        )
        is CacheStatus.REEXTRACT
    )


def test_legacy_result_without_versions_is_incompatible():
    assert cache_status(None, metadata()) is CacheStatus.REEXTRACT
    assert cache_status({"label": "stylized"}, metadata()) is CacheStatus.REEXTRACT


def test_serialized_metadata_dict_is_accepted():
    assert cache_status(asdict(metadata()), metadata()) is CacheStatus.VALID
