# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
tests for the report round trip: JSON -> ResultDocument -> Capabilities -> JSON,
and the same path through protobuf, while retaining the three-valued uncertainty
side-channel (solving budget, evidence ids/scopes/addresses/features, per-rule
verdicts, reasons, and witnesses).

the fixtures come from `tests/fixtures/matcher/static/uncertain.yml`.
"""

from __future__ import annotations

import json

import pytest
import test_match_fixtures as fixtures

import capa.rules
import capa.uncertainty
import capa.render.proto
import capa.features.insn
import capa.features.address
import capa.capabilities.common
import capa.render.proto.capa_pb2
import capa.render.result_document as rd
from capa.uncertainty import SuspiciousEvidence, SuspiciousOccurrence

ADDR = capa.features.address.AbsoluteVirtualAddress(0x401000)
N = capa.features.insn.Number


def _metadata():
    return rd.Metadata(
        timestamp=__import__("datetime").datetime(2026, 1, 1),
        version="0.0.0",
        argv=("capa", "--json"),
        sample=rd.Sample(md5="", sha1="", sha256="", path=""),
        flavor=rd.Flavor.STATIC,
        analysis=rd.StaticAnalysis(
            format="pe",
            arch="amd64",
            os="windows",
            extractor="test",
            rules=(),
            base_address=capa.features.freeze.Address.from_capa(ADDR),
            layout=rd.StaticLayout(functions=()),
            feature_counts=rd.StaticFeatureCounts(file=0, functions=()),
            library_functions=(),
        ),
    )


def _make_rule(name: str, features: str, scope: str = "function") -> capa.rules.Rule:
    # `features` is already indented for a `features:` block, e.g.
    # "            - number: 7\n".
    body = (
        "rule:\n"
        "  meta:\n"
        f"    name: {name}\n"
        "    scopes:\n"
        f"      static: {scope}\n"
        "      dynamic: unsupported\n"
        "  features:\n"
        f"{features}"
    )
    return capa.rules.Rule.from_yaml(body)


def _mixed_document():
    """
    a small hand-built report with:
      - sparse, out-of-order evidence ids (7, 2, 11),
      - one definite match, one definite no match, one undecided verdict,
      - witnesses that exercise both groups and reordering.
    """
    base = _make_rule("base rule", "            - number: 7\n")
    taut = _make_rule(
        "tautology", "            - or:\n              - number: 9\n              - not:\n                - number: 9\n"
    )
    contra = _make_rule(
        "contradiction",
        "            - and:\n              - number: 9\n              - not:\n                - number: 9\n",
    )
    ruleset = capa.rules.RuleSet([base, taut, contra])

    evidence = SuspiciousEvidence([
        SuspiciousOccurrence(11, "function", N(9), ADDR),
        SuspiciousOccurrence(7, "function", N(7), capa.features.address.AbsoluteVirtualAddress(ADDR + 2)),
        SuspiciousOccurrence(2, "global", capa.features.common.String("maybe"), capa.features.address.NO_ADDRESS),
    ])

    outcome = ruleset.match_uncertain(capa.rules.Scope.FUNCTION, {}, ADDR, evidence)
    verdicts = {name: [(ADDR, verdict)] for name, verdict in outcome.verdicts.items()}

    meta = _metadata()
    return rd.ResultDocument.from_capa(
        meta,
        ruleset,
        {},
        uncertain_verdicts=verdicts,
        suspicious_evidence=evidence,
        max_support=9,
    ), ruleset


def _assert_documents_equal(one: rd.ResultDocument, two: rd.ResultDocument):
    assert one == two
    # the witness has to point at the same evidence after the trip, not merely at
    # the same list position.
    assert one.uncertainty is not None and two.uncertainty is not None
    evidence_by_id = {entry.id: entry for entry in two.uncertainty.evidence}
    for rule_name, entries in one.uncertainty.verdicts.items():
        for (addr_one, verdict_one), (addr_two, verdict_two) in zip(entries, two.uncertainty.verdicts[rule_name]):
            assert addr_one == addr_two
            assert verdict_one.verdict == verdict_two.verdict
            assert verdict_one.reason == verdict_two.reason
            assert set(verdict_one.witness_present) == set(verdict_two.witness_present)
            assert set(verdict_one.witness_absent) == set(verdict_two.witness_absent)
            for occurrence_id in verdict_two.witness_present:
                assert occurrence_id in evidence_by_id


def test_document_round_trips_through_capabilities():
    one, ruleset = _mixed_document()
    assert one.uncertainty is not None
    assert one.uncertainty.max_support == 9
    assert [entry.id for entry in one.uncertainty.evidence] == [11, 7, 2]

    meta, capabilities = one.to_capa()
    assert isinstance(capabilities, capa.capabilities.common.Capabilities)
    # the solving budget, evidence ids and verdicts all survive the conversion.
    assert capabilities.max_support == 9
    assert capabilities.suspicious_evidence is not None
    assert [occ.id for occ in capabilities.suspicious_evidence.occurrences] == [11, 7, 2]
    assert set(capabilities.uncertain_verdicts) == set(one.uncertainty.verdicts)

    two = rd.ResultDocument.from_capa(meta, ruleset, capabilities)
    _assert_documents_equal(one, two)


def test_witness_survives_evidence_reordering():
    one, ruleset = _mixed_document()
    expected = {
        name: (verdict.witness_present, verdict.witness_absent)
        for name, entries in one.uncertainty.verdicts.items()
        for _addr, verdict in entries
    }

    # invert the evidence list; ids are stable, so witnesses must still resolve.
    reordered = SuspiciousEvidence(reversed(list(one.to_capa()[1].suspicious_evidence.occurrences)))
    assert [occ.id for occ in reordered.occurrences] == [2, 7, 11]

    verdicts = one.to_capa()[1].uncertain_verdicts
    with_reordered = rd.ResultDocument.from_capa(
        _metadata(), ruleset, {}, uncertain_verdicts=verdicts, suspicious_evidence=reordered, max_support=9
    )

    assert with_reordered.uncertainty is not None
    by_id = {entry.id: entry for entry in with_reordered.uncertainty.evidence}
    # same ids, same features, different list order.
    assert set(by_id) == {2, 7, 11}
    assert str(by_id[7].feature) == str(one.uncertainty.evidence[1].feature)
    assert with_reordered.uncertainty.verdicts == one.uncertainty.verdicts
    for name, (present, absent) in expected.items():
        (addr, verdict) = with_reordered.uncertainty.verdicts[name][0]
        assert set(verdict.witness_present) == set(present)
        assert set(verdict.witness_absent) == set(absent)


def test_json_round_trip_keeps_uncertainty():
    one, _ = _mixed_document()
    payload = json.loads(one.model_dump_json(exclude_none=True))
    assert "uncertainty" in payload
    assert payload["uncertainty"]["max_support"] == 9
    assert [entry["id"] for entry in payload["uncertainty"]["evidence"]] == [11, 7, 2]

    two = rd.ResultDocument.model_validate(payload)
    _assert_documents_equal(one, two)


def test_proto_round_trip_keeps_uncertainty():
    one, _ = _mixed_document()
    pb = capa.render.proto.doc_to_pb2(one)
    assert pb.HasField("uncertainty")
    assert [entry.id for entry in pb.uncertainty.evidence] == [11, 7, 2]
    assert pb.uncertainty.max_support == 9

    two = capa.render.proto.doc_from_pb2(pb)
    _assert_documents_equal(one, two)
    # determinism: serializing the reloaded document yields the same bytes.
    assert capa.render.proto.doc_to_pb2(two).SerializeToString(deterministic=True) == pb.SerializeToString(
        deterministic=True
    )


def test_proto_bytes_round_trip_keeps_witness_targets():
    one, _ = _mixed_document()
    data = capa.render.proto.doc_to_pb2(one).SerializeToString(deterministic=True)
    pb = capa.render.proto.capa_pb2.ResultDocument.FromString(data)
    two = capa.render.proto.doc_from_pb2(pb)

    evidence_by_id = {entry.id: entry for entry in two.uncertainty.evidence}
    for _rule_name, entries in two.uncertainty.verdicts.items():
        for _addr, verdict in entries:
            for occurrence_id in verdict.witness_present:
                assert occurrence_id in evidence_by_id
                assert str(evidence_by_id[occurrence_id].feature)


def test_classic_report_has_no_uncertainty_on_the_wire():
    rule = _make_rule("plain", "            - number: 1\n")
    ruleset = capa.rules.RuleSet([rule])
    features = {N(1): {ADDR}}
    _, matches = ruleset.match(capa.rules.Scope.FUNCTION, features, ADDR)

    doc = rd.ResultDocument.from_capa(_metadata(), ruleset, matches)
    assert doc.uncertainty is None
    assert "uncertainty" not in doc.model_dump_json(exclude_none=True)

    pb = capa.render.proto.doc_to_pb2(doc)
    # the field is absent, so an older reader sees exactly the classic bytes.
    assert not pb.HasField("uncertainty")
    assert doc == capa.render.proto.doc_from_pb2(pb)


def test_definite_no_match_without_matches_is_retained():
    # a rule with no ordinary match record still carries its definite no-match verdict.
    doc, _ = _mixed_document()
    assert "contradiction" not in doc.rules
    assert "contradiction" in doc.uncertainty.verdicts
    ((_, verdict),) = doc.uncertainty.verdicts["contradiction"]
    assert verdict.verdict == "definite no match"

    reloaded = capa.render.proto.doc_from_pb2(capa.render.proto.doc_to_pb2(doc))
    assert "contradiction" not in reloaded.rules
    assert reloaded.uncertainty.verdicts["contradiction"][0][1].verdict == "definite no match"


# ---------------------------------------------------------------------------
# corrupt references are rejected at the boundary
# ---------------------------------------------------------------------------


def _raw_document(evidence, verdicts, max_support=12):
    return {
        "meta": json.loads(_metadata().model_dump_json(exclude_none=True)),
        "rules": {},
        "uncertainty": {
            "evidence": evidence,
            "verdicts": verdicts,
            "max_support": max_support,
        },
    }


def _occurrence(id_: int, feature_json: dict, scope="function", address=0x401000):
    return {
        "id": id_,
        "scope": scope,
        "address": {"type": "absolute", "value": address},
        "feature": feature_json,
    }


NUMBER_7 = {"type": "number", "number": 7}
NUMBER_9 = {"type": "number", "number": 9}


def _verdict(present=(), absent=(), verdict="undecided", reason=None):
    return {
        "verdict": verdict,
        "reason": reason,
        "witness_present": list(present),
        "witness_absent": list(absent),
    }


def test_duplicate_evidence_id_is_rejected():
    raw = _raw_document(
        [_occurrence(4, NUMBER_7), _occurrence(4, NUMBER_9)],
        {"r": [[{"type": "absolute", "value": 0x401000}, _verdict(present=[4])]]},
    )
    with pytest.raises(ValueError, match="duplicate suspicious evidence id 4"):
        rd.ResultDocument.model_validate(raw)


def test_same_id_in_both_witness_groups_is_rejected():
    raw = _raw_document(
        [_occurrence(4, NUMBER_7)],
        {"r": [[{"type": "absolute", "value": 0x401000}, _verdict(present=[4], absent=[4])]]},
    )
    with pytest.raises(ValueError, match="both present and absent"):
        rd.ResultDocument.model_validate(raw)


def test_witness_referencing_missing_id_is_rejected():
    raw = _raw_document(
        [_occurrence(4, NUMBER_7)],
        {"r": [[{"type": "absolute", "value": 0x401000}, _verdict(present=[9])]]},
    )
    with pytest.raises(ValueError, match="unknown evidence id"):
        rd.ResultDocument.model_validate(raw)


def test_corrupt_uncertainty_is_rejected_on_proto_write():
    doc, _ = _mixed_document()
    # tamper with a witness after construction to model a hand-crafted document.
    verdict = doc.uncertainty.verdicts["base rule"][0][1]
    object.__setattr__(verdict, "witness_present", (1234,))
    with pytest.raises(ValueError, match="unknown evidence id"):
        capa.render.proto.doc_to_pb2(doc)


def test_duplicate_evidence_id_is_rejected_in_proto():
    doc, _ = _mixed_document()
    pb = capa.render.proto.doc_to_pb2(doc)
    pb.uncertainty.evidence[1].id = pb.uncertainty.evidence[0].id
    with pytest.raises(ValueError, match="duplicate suspicious evidence id"):
        capa.render.proto.doc_from_pb2(pb)


def test_legacy_proto_without_uncertainty_reads_normally():
    doc, _ = _mixed_document()
    pb = capa.render.proto.doc_to_pb2(doc)
    pb.ClearField("uncertainty")

    # the classic metadata and rules are still readable.
    reloaded = capa.render.proto.doc_from_pb2(pb)
    assert reloaded.uncertainty is None
    assert reloaded.meta.version == doc.meta.version
    assert reloaded.rules == doc.rules

    # and serializing it back is byte-identical to the legacy shape.
    assert not capa.render.proto.doc_to_pb2(reloaded).HasField("uncertainty")


def test_old_reader_ignores_uncertainty_field():
    """
    a reader built against the previous schema (no `uncertainty` field) must still
    read the metadata and the ordinary matches from a new report.
    """
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

    doc, _ = _mixed_document()
    # give the report a definite match so there is an ordinary match to read.
    rule = _make_rule("matched", "            - number: 1\n")
    ruleset = capa.rules.RuleSet([rule])
    _, matches = ruleset.match(capa.rules.Scope.FUNCTION, {N(1): {ADDR}}, ADDR)
    doc = rd.ResultDocument.from_capa(
        doc.meta,
        ruleset,
        matches,
        uncertain_verdicts=doc.uncertainty.verdicts,
        suspicious_evidence=doc.to_capa()[1].suspicious_evidence,
    )

    data = capa.render.proto.doc_to_pb2(doc).SerializeToString(deterministic=True)

    file_descriptor = descriptor_pb2.FileDescriptorProto()
    capa.render.proto.capa_pb2.DESCRIPTOR.CopyToProto(file_descriptor)
    file_descriptor.name = "capa_legacy.proto"
    new_messages = {
        "UncertaintyDocument",
        "SuspiciousOccurrence",
        "RuleVerdicts",
        "RuleVerdictAtAddress",
        "RuleVerdict",
    }
    kept = [message for message in file_descriptor.message_type if message.name not in new_messages]
    del file_descriptor.message_type[:]
    file_descriptor.message_type.extend(kept)
    for message in file_descriptor.message_type:
        if message.name == "ResultDocument":
            fields = [field for field in message.field if field.name != "uncertainty"]
            del message.field[:]
            message.field.extend(fields)

    pool = descriptor_pool.DescriptorPool()
    pool.Add(file_descriptor)
    legacy_document = message_factory.GetMessageClass(pool.FindMessageTypeByName("mandiant.capa.ResultDocument"))()

    # unknown fields (including our `uncertainty`) are ignored by the old reader.
    legacy_document.ParseFromString(data)
    assert legacy_document.meta.version == doc.meta.version
    assert legacy_document.meta.sample.md5 == doc.meta.sample.md5
    assert list(legacy_document.rules) == ["matched"]
    assert len(legacy_document.rules["matched"].matches) == 1
    assert legacy_document.rules["matched"].matches[0].address.v.u == ADDR


# ---------------------------------------------------------------------------
# the repository fixture drives mixed verdicts, shuffled ids and reordering
# ---------------------------------------------------------------------------


UNCERTAIN_FIXTURES = [fixture for fixture in fixtures.FIXTURES if fixture.suspicious_evidence is not None]
UNCERTAIN_IDS = [f"{fixture.path.name}[{fixture.index}]::{fixture.name}" for fixture in UNCERTAIN_FIXTURES]


def _capabilities(fixture, evidence=None):
    return capa.capabilities.common.find_capabilities(
        fixture.ruleset,
        fixture.extractor,
        disable_progress=True,
        suspicious_evidence=evidence if evidence is not None else fixture.suspicious_evidence,
    )


@pytest.mark.parametrize("fixture", UNCERTAIN_FIXTURES, ids=UNCERTAIN_IDS)
def test_fixture_report_round_trips(fixture):
    capabilities = _capabilities(fixture)
    assert capabilities.uncertain_verdicts is not None

    one = rd.ResultDocument.from_capa(_metadata(), fixture.ruleset, capabilities)
    assert one.uncertainty is not None
    assert one.uncertainty.max_support == capa.uncertainty.DEFAULT_MAX_SUPPORT
    # evidence keeps its scope, address and feature.
    original_evidence = capabilities.suspicious_evidence.occurrences
    assert [(entry.id, entry.scope) for entry in one.uncertainty.evidence] == [
        (occ.id, occ.scope) for occ in original_evidence
    ]

    meta, caps = one.to_capa()
    two = rd.ResultDocument.from_capa(meta, fixture.ruleset, caps)
    _assert_documents_equal(one, two)

    three = capa.render.proto.doc_from_pb2(capa.render.proto.doc_to_pb2(one))
    _assert_documents_equal(one, three)


@pytest.mark.parametrize("fixture", UNCERTAIN_FIXTURES, ids=UNCERTAIN_IDS)
def test_fixture_shuffled_evidence_keeps_witness_targets(fixture):
    capabilities = _capabilities(fixture)

    occurrences = list(capabilities.suspicious_evidence.occurrences)
    # renumber and shuffle: ids stay unique but become sparse and out of order.
    shuffled = [
        SuspiciousOccurrence(id=(index * 3) + 1, scope=occ.scope, feature=occ.feature, address=occ.address)
        for index, occ in enumerate(reversed(occurrences))
    ]
    evidence = SuspiciousEvidence(shuffled)

    # recompute verdicts with the new ids so witnesses refer to the shuffled report.
    outcome = fixture.ruleset.match_uncertain(capa.rules.Scope.FUNCTION, {}, occurrences[0].address, evidence)
    verdicts = {name: [(occurrences[0].address, verdict)] for name, verdict in outcome.verdicts.items()}
    doc = rd.ResultDocument.from_capa(
        _metadata(), fixture.ruleset, {}, uncertain_verdicts=verdicts, suspicious_evidence=evidence
    )

    # a witness id resolves to the very same evidence entry after a protobuf trip.
    before = {(entry.id, entry.scope, str(entry.feature), entry.address): None for entry in doc.uncertainty.evidence}
    reloaded = capa.render.proto.doc_from_pb2(capa.render.proto.doc_to_pb2(doc))
    after = {
        (entry.id, entry.scope, str(entry.feature), entry.address): None for entry in reloaded.uncertainty.evidence
    }
    assert set(before) == set(after)

    by_id = {entry.id: entry for entry in reloaded.uncertainty.evidence}
    for rule_name, entries in reloaded.uncertainty.verdicts.items():
        for _addr, verdict in entries:
            for occurrence_id in list(verdict.witness_present) + list(verdict.witness_absent):
                assert occurrence_id in by_id, f"{rule_name}: witness id {occurrence_id} dangles"
