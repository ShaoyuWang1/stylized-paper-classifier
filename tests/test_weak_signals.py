from stylized_papers.classification.models import EvidencePacket, EvidenceSpan
from stylized_papers.classification.signals import extract_signals


def packet(
    abstract: str,
    keywords: list[str],
    spans: list[EvidenceSpan] | None = None,
) -> EvidencePacket:
    return EvidencePacket(
        doi="doi",
        title="title",
        abstract=abstract,
        keywords=keywords,
        pdf_path=None,
        page_text={},
        spans=spans or [],
        headings=[],
        warnings=[],
        input_fingerprint="fp",
    )


def test_hybrid_signals_are_both_retained():
    signals = extract_signals(
        packet(
            "We develop a theoretical model and conduct a randomized field "
            "experiment.",
            ["game theory", "field experiment"],
        )
    )

    assert {signal.kind for signal in signals} >= {"analytical", "empirical"}


def test_signals_are_evidence_not_labels():
    signals = extract_signals(
        packet("", ["empirical operations management", "game theory"])
    )

    assert signals
    assert all(not hasattr(signal, "label") for signal in signals)
    assert all(not hasattr(signal, "confidence") for signal in signals)


def test_queueing_in_extension_does_not_erase_duopoly_signal():
    signals = extract_signals(
        packet(
            "We study duopolistic competition. An extension allows queueing "
            "inefficiency.",
            [],
        )
    )

    assert {signal.kind for signal in signals} >= {"analytical", "technical"}


def test_signal_retains_page_and_source_for_pdf_evidence():
    signals = extract_signals(
        packet(
            "",
            [],
            [
                EvidenceSpan(
                    "model",
                    6,
                    "The platform and seller play a Stackelberg game.",
                    "3. Model",
                )
            ],
        )
    )

    stackelberg = next(signal for signal in signals if signal.name == "stackelberg")
    assert stackelberg.source == "model"
    assert stackelberg.page == 6
    assert "Stackelberg" in stackelberg.excerpt


def test_duplicate_matches_from_same_source_are_deduplicated():
    signals = extract_signals(packet("Nash equilibrium and Nash equilibrium.", []))

    nash = [signal for signal in signals if signal.name == "nash_equilibrium"]
    assert len(nash) == 1
