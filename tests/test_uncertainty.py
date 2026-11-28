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
tests for three-valued matching over suspicious feature occurrences.

the exhaustive tests below enumerate every completion and compare the symbolic
verdict against brute-force evaluation with the classic engine, so the
three-valued conclusions are verified against ground truth rather than asserted
in isolation.
"""

from __future__ import annotations

import textwrap

import pytest

import capa.rules
import capa.engine
import capa.features.insn
import capa.features.common
from capa.uncertainty import (
    DEFAULT_MAX_SUPPORT,
    Verdict,
    UncertainOutcome,
    SuspiciousEvidence,
    SuspiciousOccurrence,
)

ADDR = 0x401000
N = capa.features.insn.Number


def make_rule(name: str, features_yaml: str, scope: str = "function", namespace=None):
    namespace_line = f"            namespace: {namespace}\n" if namespace else ""
    return capa.rules.Rule.from_yaml(
        textwrap.dedent(
            f"""
        rule:
          meta:
            name: {name}
{namespace_line}            scopes:
              static: {scope}
              dynamic: unsupported
          features:
{features_yaml}
    """
        )
    )


def occ(id_, feature, address=ADDR, scope="function") -> SuspiciousOccurrence:
    from capa.features.address import AbsoluteVirtualAddress

    if isinstance(address, int):
        address = AbsoluteVirtualAddress(address)
    return SuspiciousOccurrence(id=id_, scope=scope, feature=feature, address=address)


# ---------------------------------------------------------------------------
# requirement 1: input model, partial completions, duplicate listings
# ---------------------------------------------------------------------------


def test_suspicious_evidence_dedup_and_partial_completion():
    evidence = SuspiciousEvidence([
        occ(0, N(1)),
        occ(0, N(1)),  # same scope/feature/address -> same occurrence
        occ(1, N(2)),
    ])
    assert len(evidence) == 2
    assert [o.id for o in evidence.occurrences] == [0, 1]

    # a completion may keep any subset; confirmed features are always present.
    from capa.uncertainty import materialize_completion

    completed = materialize_completion({N(9): {ADDR}}, evidence, frozenset({0}))
    assert N(1) in completed and N(2) not in completed and N(9) in completed

    completed = materialize_completion({}, evidence, frozenset())
    assert N(1) not in completed and N(2) not in completed


def test_suspicious_evidence_scopes_and_containment():
    evidence = SuspiciousEvidence([
        occ(0, N(1), scope="instruction"),
        occ(1, N(2), scope="basic block"),
        occ(2, N(3), scope="function"),
    ])
    assert {o.id for o in evidence.for_scope(capa.rules.Scope.INSTRUCTION).occurrences} == {0}
    assert {o.id for o in evidence.for_scope(capa.rules.Scope.BASIC_BLOCK).occurrences} == {0, 1}
    assert {o.id for o in evidence.for_scope(capa.rules.Scope.FUNCTION).occurrences} == {0, 1, 2}


# ---------------------------------------------------------------------------
# requirement 2: three verdicts, exactness up to 12, budget beyond it
# ---------------------------------------------------------------------------


def test_three_verdicts_are_distinguished():
    rule_undecided = make_rule("u", "            - and:\n              - number: 1\n              - number: 2\n")
    rule_match = make_rule("m", "            - or:\n              - number: 1\n              - number: 2\n")
    rule_nomatch = make_rule("n", "            - and:\n              - number: 1\n              - number: 2\n")

    rs = capa.rules.RuleSet([rule_undecided, rule_match, rule_nomatch])
    evidence = SuspiciousEvidence([occ(0, N(1)), occ(1, N(2))])

    outcome = rs.match_uncertain(capa.rules.Scope.FUNCTION, {}, ADDR, evidence)
    assert outcome.verdicts["u"].verdict is Verdict.UNDECIDED

    # a confirmed disjunct makes the OR a definite match regardless of completions.
    outcome = rs.match_uncertain(capa.rules.Scope.FUNCTION, {N(1): {ADDR}}, ADDR, evidence)
    assert outcome.verdicts["m"].verdict is Verdict.DEFINITE_MATCH

    # rule whose required feature cannot appear under any completion:
    # number 1 only has one suspicious occurrence, so count == 2 is impossible.
    rs2 = capa.rules.RuleSet([make_rule("x", "            - count(number(1)): 2\n")])
    outcome = rs2.match_uncertain(capa.rules.Scope.FUNCTION, {N(5): {ADDR}}, ADDR, SuspiciousEvidence([occ(0, N(1))]))
    assert outcome.verdicts["x"].verdict is Verdict.DEFINITE_NO_MATCH


def test_exact_for_twelve_variables():
    # 12 suspicious occurrences feeding one big OR: must stay exact (undecided, not a budget cut).
    rule = capa.rules.Rule(
        name="big-or",
        scopes=capa.rules.Scopes(static=capa.rules.Scope.FUNCTION),
        statement=capa.engine.Or([N(i) for i in range(12)]),
        meta={"name": "big-or", "scopes": {"static": "function"}},
    )
    rs = capa.rules.RuleSet([rule])
    evidence = SuspiciousEvidence([occ(i, N(i)) for i in range(12)])
    outcome = rs.match_uncertain(capa.rules.Scope.FUNCTION, {}, ADDR, evidence)
    verdict = outcome.verdicts["big-or"]
    assert verdict.verdict is Verdict.UNDECIDED
    assert verdict.reason is None or "budget" not in verdict.reason
    assert len(outcome.rule_exprs["big-or"].support) == 12


def test_budget_exceeded_returns_reasoned_undecided():
    # 13 variables with a budget of 12: the solver must refuse to guess.
    rule = capa.rules.Rule(
        name="huge-or",
        scopes=capa.rules.Scopes(static=capa.rules.Scope.FUNCTION),
        statement=capa.engine.Or([N(i) for i in range(13)]),
        meta={"name": "huge-or", "scopes": {"static": "function"}},
    )
    rs = capa.rules.RuleSet([rule])
    evidence = SuspiciousEvidence([occ(i, N(i)) for i in range(13)])
    outcome = rs.match_uncertain(capa.rules.Scope.FUNCTION, {}, ADDR, evidence, max_support=DEFAULT_MAX_SUPPORT)
    verdict = outcome.verdicts["huge-or"]
    assert verdict.verdict is Verdict.UNDECIDED
    assert verdict.reason is not None and "budget" in verdict.reason


def test_smaller_budget_triggers_earlier():
    rule = capa.rules.Rule(
        name="small",
        scopes=capa.rules.Scopes(static=capa.rules.Scope.FUNCTION),
        statement=capa.engine.Or([N(i) for i in range(5)]),
        meta={"name": "small", "scopes": {"static": "function"}},
    )
    rs = capa.rules.RuleSet([rule])
    evidence = SuspiciousEvidence([occ(i, N(i)) for i in range(5)])
    outcome = rs.match_uncertain(capa.rules.Scope.FUNCTION, {}, ADDR, evidence, max_support=3)
    assert outcome.verdicts["small"].verdict is Verdict.UNDECIDED
    assert "budget" in outcome.verdicts["small"].reason


def test_constant_folding_avoids_budget_for_tautologies():
    # rules built only from constants fold before tables grow, even with many variables present.
    taut = make_rule(
        "folded",
        "            - or:\n              - number: 1\n              - not:\n                - number: 1\n",
    )
    rs = capa.rules.RuleSet([taut])
    evidence = SuspiciousEvidence([occ(i, N(i)) for i in range(13)])
    outcome = rs.match_uncertain(capa.rules.Scope.FUNCTION, {}, ADDR, evidence, max_support=4)
    assert outcome.verdicts["folded"].verdict is Verdict.DEFINITE_MATCH
    assert outcome.verdicts["folded"].reason is None


# ---------------------------------------------------------------------------
# requirement 3: shared existence, shared string, A or not A / A and not A
# ---------------------------------------------------------------------------


def test_shared_occurrence_across_conditions():
    rule = make_rule(
        "shared",
        "            - and:\n              - number: 1\n              - or:\n                - number: 1\n                - number: 2\n",
    )
    rs = capa.rules.RuleSet([rule])
    evidence = SuspiciousEvidence([occ(0, N(1)), occ(1, N(2))])
    outcome = rs.match_uncertain(capa.rules.Scope.FUNCTION, {}, ADDR, evidence)
    # both references to number(1) resolve to variable 0; the rule reduces to N(1) alone.
    assert outcome.rule_exprs["shared"].support == (0,)
    assert outcome.verdicts["shared"].verdict is Verdict.UNDECIDED


def test_a_or_not_a_and_a_and_not_a():
    taut = make_rule(
        "taut", "            - or:\n              - number: 1\n              - not:\n                - number: 1\n"
    )
    contra = make_rule(
        "contra", "            - and:\n              - number: 1\n              - not:\n                - number: 1\n"
    )
    rs = capa.rules.RuleSet([taut, contra])
    evidence = SuspiciousEvidence([occ(0, N(1))])
    outcome = rs.match_uncertain(capa.rules.Scope.FUNCTION, {}, ADDR, evidence)
    assert outcome.verdicts["taut"].verdict is Verdict.DEFINITE_MATCH
    assert outcome.verdicts["contra"].verdict is Verdict.DEFINITE_NO_MATCH


def test_substring_and_regex_share_string_variable():
    rule = make_rule(
        "str",
        "            - and:\n              - substring: abc\n              - string: /abc/\n",
    )
    rs = capa.rules.RuleSet([rule])
    evidence = SuspiciousEvidence([occ(0, capa.features.common.String("zabcz"))])
    outcome = rs.match_uncertain(capa.rules.Scope.FUNCTION, {}, ADDR, evidence)
    assert outcome.rule_exprs["str"].support == (0,)
    assert outcome.verdicts["str"].verdict is Verdict.UNDECIDED


# ---------------------------------------------------------------------------
# requirement 4: and/or/not/some/count + match dependencies, same completion
# ---------------------------------------------------------------------------


def test_all_statements_agree_with_oracle():
    rules = [
        make_rule("and12", "            - and:\n              - number: 1\n              - number: 2\n"),
        make_rule("or12", "            - or:\n              - number: 1\n              - number: 2\n"),
        make_rule(
            "not1", "            - and:\n              - number: 4\n              - not:\n                - number: 1\n"
        ),
        make_rule(
            "some2",
            "            - 2 or more:\n              - number: 1\n              - number: 2\n              - number: 3\n",
        ),
        make_rule("count2", "            - count(number(1)): 2\n"),
    ]
    rs = capa.rules.RuleSet(rules)
    ordered = rs.rules_by_scope[capa.rules.Scope.FUNCTION]
    evidence = SuspiciousEvidence([
        occ(0, N(1), address=ADDR),
        occ(1, N(1), address=ADDR + 2),
        occ(2, N(2), address=ADDR + 4),
        occ(3, N(3), address=ADDR + 6),
    ])
    confirmed = {N(4): {ADDR}}
    outcome = rs.match_uncertain(capa.rules.Scope.FUNCTION, confirmed, ADDR, evidence)
    _assert_matches_oracle(rs, ordered, capa.rules.Scope.FUNCTION, confirmed, evidence, outcome)


def test_match_dependency_uses_same_completion():
    base = make_rule("base", "            - number: 1\n")
    dependent = make_rule("dependent", "            - match: base\n")
    rs = capa.rules.RuleSet([base, dependent])
    evidence = SuspiciousEvidence([occ(0, N(1))])
    outcome = rs.match_uncertain(capa.rules.Scope.FUNCTION, {}, ADDR, evidence)
    assert outcome.verdicts["base"].verdict is Verdict.UNDECIDED
    assert outcome.verdicts["dependent"].verdict is Verdict.UNDECIDED
    # exactly the same boolean function, not two independent unknowns.
    assert outcome.rule_exprs["base"] == outcome.rule_exprs["dependent"]


def test_match_dependency_correlated_contradiction_and_tautology():
    base = make_rule("base", "            - number: 1\n")
    contra = make_rule(
        "contra",
        "            - and:\n              - match: base\n              - not:\n                - match: base\n",
    )
    taut = make_rule(
        "taut",
        "            - or:\n              - match: base\n              - not:\n                - match: base\n",
    )
    rs = capa.rules.RuleSet([base, contra, taut])
    evidence = SuspiciousEvidence([occ(0, N(1))])
    outcome = rs.match_uncertain(capa.rules.Scope.FUNCTION, {}, ADDR, evidence)
    assert outcome.verdicts["contra"].verdict is Verdict.DEFINITE_NO_MATCH
    assert outcome.verdicts["taut"].verdict is Verdict.DEFINITE_MATCH


def test_namespace_dependency_disjunction():
    member = make_rule("member", "            - api: CreateFile\n", namespace="file/create/foo")
    dependent = make_rule("dependent", "            - match: file/create\n")
    rs = capa.rules.RuleSet([member, dependent])
    evidence = SuspiciousEvidence([occ(0, capa.features.insn.API("CreateFile"))])
    outcome = rs.match_uncertain(capa.rules.Scope.FUNCTION, {}, ADDR, evidence)
    assert outcome.verdicts["member"].verdict is Verdict.UNDECIDED
    assert outcome.verdicts["dependent"].verdict is Verdict.UNDECIDED
    assert outcome.rule_exprs["member"] == outcome.rule_exprs["dependent"]


def test_undecided_dependency_is_never_a_fact():
    # an unresolvable match reference stays an external variable rather than being
    # guessed present or absent. exercise the engine matcher directly, since RuleSet
    # construction itself rejects rules with missing dependencies.
    dependent = make_rule(
        "dangling",
        "            - or:\n              - match: does-not-exist\n              - number: 1\n",
    )
    evidence = SuspiciousEvidence([occ(0, N(1))])
    from capa.features.address import AbsoluteVirtualAddress

    outcome = capa.engine.match_uncertain([dependent], {}, AbsoluteVirtualAddress(ADDR), evidence)
    verdict = outcome.verdicts["dangling"]
    assert verdict.verdict is Verdict.UNDECIDED
    assert "does-not-exist" in (verdict.reason or "")
    # the external (negative) variable is what keeps it undecided.
    assert any(variable_id < 0 for variable_id in outcome.rule_exprs["dangling"].support)


# ---------------------------------------------------------------------------
# requirement 5: candidate indexing, freeze round trip, JSON document
# ---------------------------------------------------------------------------


def test_suspicious_only_rule_is_not_filtered_out():
    rule = make_rule("only-suspicious", "            - number: 42\n")
    rs = capa.rules.RuleSet([rule])
    evidence = SuspiciousEvidence([occ(0, N(42))])
    outcome = rs.match_uncertain(capa.rules.Scope.FUNCTION, {N(1): {ADDR}}, ADDR, evidence)
    assert "only-suspicious" in outcome.verdicts
    assert outcome.verdicts["only-suspicious"].verdict is Verdict.UNDECIDED


def test_freeze_roundtrip_preserves_evidence_and_verdict():
    import capa.features.freeze as frz
    import capa.features.extractors.null as nullmod
    from capa.features.address import AbsoluteVirtualAddress
    from capa.features.extractors.base_extractor import SampleHashes

    extractor = nullmod.NullStaticFeatureExtractor(
        base_address=AbsoluteVirtualAddress(ADDR),
        sample_hashes=SampleHashes.from_bytes(b"x"),
        global_features=[],
        file_features=[],
        functions={},
    )
    evidence = SuspiciousEvidence([
        occ(0, N(7), address=AbsoluteVirtualAddress(ADDR)),
        occ(1, capa.features.common.String("maybe"), address=AbsoluteVirtualAddress(ADDR + 1)),
    ])

    blob = frz.dump(extractor, suspicious_evidence=evidence)
    _, reloaded = frz.load_with_suspicious(blob)
    assert reloaded is not None and len(reloaded) == 2
    assert [o.feature for o in reloaded.occurrences] == [N(7), capa.features.common.String("maybe")]

    rule = make_rule("frozen", "            - number: 7\n")
    rs = capa.rules.RuleSet([rule])
    first = rs.match_uncertain(capa.rules.Scope.FUNCTION, {}, ADDR, evidence)
    second = rs.match_uncertain(capa.rules.Scope.FUNCTION, {}, ADDR, reloaded)
    assert first.verdicts["frozen"].verdict is second.verdicts["frozen"].verdict

    # files without evidence keep the classic format.
    assert b"suspicious" not in frz.dump(extractor)


def test_result_document_carries_uncertainty_section():
    import json as jsonlib

    import capa.render.json as rjson
    import capa.render.result_document as rdoc
    from capa.features.address import AbsoluteVirtualAddress

    rule = make_rule("doc-rule", "            - and:\n              - mnemonic: mov\n              - number: 7\n")
    rs = capa.rules.RuleSet([rule])
    address = AbsoluteVirtualAddress(ADDR)
    evidence = SuspiciousEvidence([occ(0, N(7), address=address)])
    outcome = rs.match_uncertain(
        capa.rules.Scope.FUNCTION,
        {capa.features.insn.Mnemonic("mov"): {address}},
        address,
        evidence,
    )

    verdicts = {"doc-rule": [(address, outcome.verdicts["doc-rule"])]}
    metadata = _minimal_metadata()
    document = rdoc.ResultDocument.from_capa(
        meta=metadata,
        rules=rs,
        capabilities={},
        uncertain_verdicts=verdicts,
        suspicious_evidence=evidence,
        max_support=DEFAULT_MAX_SUPPORT,
    )
    assert document.uncertainty is not None
    assert len(document.uncertainty.evidence) == 1
    assert document.uncertainty.max_support == DEFAULT_MAX_SUPPORT
    assert "doc-rule" in document.uncertainty.verdicts

    payload = jsonlib.loads(
        rjson.render(
            metadata,
            rs,
            {},
            uncertain_verdicts=verdicts,
            suspicious_evidence=evidence,
        )
    )
    assert "uncertainty" in payload
    assert payload["uncertainty"]["verdicts"]["doc-rule"][0][1]["verdict"] == "undecided"

    # without evidence the classic document shape is unchanged (no uncertainty key).
    classic = rdoc.ResultDocument.from_capa(meta=metadata, rules=rs, capabilities={})
    assert classic.uncertainty is None
    assert "uncertainty" not in classic.model_dump_json(exclude_none=True)


def _minimal_metadata():
    import datetime

    import capa.features.freeze as frz
    import capa.render.result_document as rdoc
    from capa.features.address import AbsoluteVirtualAddress

    return rdoc.Metadata(
        timestamp=datetime.datetime(2026, 1, 1),
        version="0.0.0",
        argv=(),
        sample=rdoc.Sample(md5="", sha1="", sha256="", path=""),
        flavor=rdoc.Flavor.STATIC,
        analysis=rdoc.StaticAnalysis(
            format="pe",
            arch="amd64",
            os="windows",
            extractor="test",
            rules=(),
            base_address=frz.Address.from_capa(AbsoluteVirtualAddress(0)),
            layout=rdoc.StaticLayout(functions=()),
            feature_counts=rdoc.StaticFeatureCounts(file=0, functions=()),
            library_functions=(),
        ),
    )


# ---------------------------------------------------------------------------
# requirement 6: memory budget under tracemalloc
# ---------------------------------------------------------------------------


def test_memory_peak_with_64_occurrences_and_500_rules():
    tracemalloc = pytest.importorskip("tracemalloc")

    # 64 suspicious occurrences shared by 500 rules made of tautology/contradiction
    # subexpressions, which must still yield definite conclusions.
    occurrences = [occ(i, N(i), address=ADDR + i) for i in range(64)]
    evidence = SuspiciousEvidence(occurrences)

    rules = []
    for i in range(500):
        variable = N(i % 64)
        if i % 2 == 0:
            statement = capa.engine.Or([variable, capa.engine.Not(variable)])
        else:
            statement = capa.engine.And([variable, capa.engine.Not(variable)])
        rules.append(
            capa.rules.Rule(
                name=f"r{i}",
                scopes=capa.rules.Scopes(static=capa.rules.Scope.FUNCTION),
                statement=statement,
                meta={"name": f"r{i}", "scopes": {"static": "function"}},
            )
        )

    rs = capa.rules.RuleSet(rules)
    tracemalloc.start()
    try:
        _, peak_before = tracemalloc.get_traced_memory()
        outcome = rs.match_uncertain(capa.rules.Scope.FUNCTION, {}, ADDR, evidence)
        _, peak_after = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    delta = peak_after - peak_before
    assert delta <= 64 * 1024 * 1024, f"peak delta {delta} bytes exceeds 64 MiB"

    for i, rule in enumerate(rules):
        verdict = outcome.verdicts[rule.name].verdict
        expected = Verdict.DEFINITE_MATCH if i % 2 == 0 else Verdict.DEFINITE_NO_MATCH
        assert verdict is expected, (rule.name, verdict)


# ---------------------------------------------------------------------------
# requirement 8: no suspicious evidence -> identical classic semantics
# ---------------------------------------------------------------------------


def test_no_evidence_matches_classic_engine():
    rules = [
        make_rule("and12", "            - and:\n              - number: 1\n              - number: 2\n"),
        make_rule("or12", "            - or:\n              - number: 1\n              - number: 2\n"),
    ]
    rs = capa.rules.RuleSet(rules)
    features = {N(1): {ADDR}, capa.features.insn.Mnemonic("mov"): {ADDR}}

    _, classic = rs.match(capa.rules.Scope.FUNCTION, features, ADDR)
    outcome = rs.match_uncertain(capa.rules.Scope.FUNCTION, features, ADDR, SuspiciousEvidence())

    for rule in rules:
        if rule.name in classic:
            assert outcome.verdicts[rule.name].verdict is Verdict.DEFINITE_MATCH
        else:
            assert outcome.verdicts[rule.name].verdict is Verdict.DEFINITE_NO_MATCH


# ---------------------------------------------------------------------------
# exhaustive oracle helper
# ---------------------------------------------------------------------------


def _assert_matches_oracle(ruleset, ordered_rules, scope, confirmed, evidence, outcome: UncertainOutcome):
    import collections

    scoped = evidence.for_scope(scope)
    hits = {name: set() for name in outcome.verdicts}
    for bits in range(1 << len(scoped)):
        completed = collections.defaultdict(set)
        for feature, locations in confirmed.items():
            completed[feature].update(locations)
        for occurrence in scoped.occurrences:
            if (bits >> occurrence.id) & 1:
                completed[occurrence.feature].add(occurrence.address)
        _, matches = ruleset.match(scope, completed, ADDR)
        for name in hits:
            hits[name].add(name in matches)

    for name, observed in hits.items():
        symbolic = outcome.verdicts[name].verdict
        expected = (
            Verdict.DEFINITE_MATCH
            if observed == {True}
            else Verdict.DEFINITE_NO_MATCH
            if observed == {False}
            else Verdict.UNDECIDED
        )
        assert symbolic is expected, (name, symbolic, observed)
