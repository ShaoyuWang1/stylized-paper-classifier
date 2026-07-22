from stylized_papers.tools.evaluation import evaluate


def reference_records():
    labels = [
        "stylized_core",
        "stylized_core",
        "hybrid",
        "not_stylized",
        "not_stylized",
        "uncertain",
    ]
    return [
        {
            "doi": f"10.1/{index}",
            "label": label,
            "_journal": "ms" if index < 3 else "poms",
            "_year": 2017 + index,
            "_rule_family": "S2" if index % 2 else "S3",
        }
        for index, label in enumerate(labels)
    ]


def predictions():
    labels = [
        "stylized_core",
        "hybrid",
        "uncertain",
        "not_stylized",
        "stylized_core",
        "uncertain",
    ]
    judge_pairs = [
        ("stylized_core", "stylized_core"),
        ("stylized_core", "hybrid"),
        ("hybrid", "not_stylized"),
        ("not_stylized", "not_stylized"),
        ("stylized_core", "stylized_core"),
        ("uncertain", "uncertain"),
    ]
    return [
        {
            "doi": f"10.1/{index}",
            "label": label,
            "judge_a_label": pair[0],
            "judge_b_label": pair[1],
            "adjudicated": index in {1, 2},
        }
        for index, (label, pair) in enumerate(zip(labels, judge_pairs))
    ]


def test_evaluate_has_hand_computed_confusion_and_selective_metrics():
    report = evaluate(reference_records(), predictions())

    assert report["support"] == 6
    assert report["confusion_matrix"]["stylized_core"] == {
        "stylized_core": 1,
        "hybrid": 1,
        "not_stylized": 0,
        "uncertain": 0,
    }
    assert report["confusion_matrix"]["hybrid"]["uncertain"] == 1
    assert report["confusion_matrix"]["not_stylized"]["stylized_core"] == 1
    assert report["coverage"] == 4 / 6
    assert report["judge_agreement"] == 4 / 6
    assert report["adjudication_rate"] == 2 / 6
    assert report["selected_views"]["stylized_core"] == {
        "support": 5,
        "tp": 1,
        "fp": 1,
        "fn": 1,
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
    }
    inclusive = report["selected_views"]["stylized_core_plus_hybrid"]
    assert inclusive["precision"] == 2 / 3
    assert inclusive["recall"] == 2 / 3
    assert inclusive["f1"] == 2 / 3


def test_zero_denominators_are_none():
    refs = [{"doi": "a", "label": "not_stylized"}]
    preds = [{"doi": "a", "label": "not_stylized"}]

    report = evaluate(refs, preds)
    metrics = report["selected_views"]["stylized_core"]

    assert metrics["precision"] is None
    assert metrics["recall"] is None
    assert metrics["f1"] is None
    assert report["judge_agreement"] is None
    assert report["adjudication_rate"] is None


def test_grouped_metrics_have_year_buckets_and_low_support_marker():
    report = evaluate(reference_records(), predictions())

    assert set(report["groups"]) == {"journal", "year_bucket", "rule_family"}
    assert "2015-2018" in report["groups"]["year_bucket"]
    assert "2019-2022" in report["groups"]["year_bucket"]
    assert report["groups"]["journal"]["ms"]["low_support"] is True
    assert report["groups"]["journal"]["ms"]["support"] == 3


def test_missing_predictions_are_counted_as_uncertain():
    report = evaluate(reference_records()[:2], predictions()[:1])

    assert report["support"] == 2
    assert report["confusion_matrix"]["stylized_core"]["uncertain"] == 1
    assert report["coverage"] == 0.5
