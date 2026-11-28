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

import textwrap
import tracemalloc
from pathlib import Path

import pytest

import capa.rules
import capa.engine as ceng
import capa.loader
import capa.features.insn
import capa.features.common
import capa.features.freeze
import capa.capabilities.dynamic
import capa.features.extractors.null
from capa.features.address import (
    ThreadAddress,
    ProcessAddress,
    DynamicCallAddress,
)
from capa.render.result_document import ResultDocument, SequenceStatement
from capa.features.extractors.base_extractor import SampleHashes

SAMPLE_HASHES = SampleHashes.from_bytes(b"sequence")


def _thread(tid: int = 1) -> ThreadAddress:
    return ThreadAddress(ProcessAddress(pid=1), tid)


def _call(tid: int, call_id: int) -> DynamicCallAddress:
    return DynamicCallAddress(thread=_thread(tid), id=call_id)


def _api(name: str, tid: int = 1, call_id: int = 1):
    addr = _call(tid, call_id)
    return (addr, capa.features.insn.API(name))


def make_extractor(calls_by_thread, global_features=None) -> capa.features.extractors.null.NullDynamicFeatureExtractor:
    """
    build a null dynamic extractor.

    args:
      calls_by_thread: mapping of tid -> list of (call_id, [feature names/objects]).
    """
    processes = {}
    threads = {}
    for tid, calls in calls_by_thread.items():
        thread_addr = _thread(tid)
        call_map = {}
        for call_id, features in calls:
            addr = _call(tid, call_id)
            call_map[addr] = capa.features.extractors.null.CallFeatures(
                name=f"call-{call_id}",
                features=[
                    (addr, f if isinstance(f, capa.features.common.Feature) else capa.features.insn.API(f))
                    for f in features
                ],
            )
        threads[thread_addr] = capa.features.extractors.null.ThreadFeatures(features=[], calls=call_map)

    processes[ProcessAddress(pid=1)] = capa.features.extractors.null.ProcessFeatures(
        name="sample.exe",
        features=[],
        threads=threads,
    )

    return capa.features.extractors.null.NullDynamicFeatureExtractor(
        base_address=capa.features.address.NO_ADDRESS,
        sample_hashes=SAMPLE_HASHES,
        global_features=global_features or [],
        file_features=[],
        processes=processes,
    )


def thread_sequence_rule(segments_yaml: str, name: str = "sequence rule", max_span: int = 8) -> str:
    return textwrap.dedent(
        f"""
        rule:
            meta:
                name: {name}
                scopes:
                    static: unsupported
                    dynamic: thread
            features:
                - and:
                    - sequence:
                        - max-span: {max_span}
{segments_yaml}
        """
    )


# ---------------------------------------------------------------------------
# rule loading validation: segment count, span, scope, dependencies
# ---------------------------------------------------------------------------


def _load_rule(yaml_text):
    return capa.rules.Rule.from_yaml(textwrap.dedent(yaml_text))


def test_sequence_requires_at_least_two_segments():
    rule = """
        rule:
            meta:
                name: too short
                scopes:
                    static: unsupported
                    dynamic: thread
            features:
                - and:
                    - sequence:
                        - max-span: 4
                        - api: CreateFileW
    """
    with pytest.raises(capa.rules.InvalidRule, match="at least two"):
        _load_rule(rule)


def test_sequence_requires_max_span():
    rule = """
        rule:
            meta:
                name: no span
                scopes:
                    static: unsupported
                    dynamic: thread
            features:
                - and:
                    - sequence:
                        - api: CreateFileW
                        - api: WriteFile
    """
    with pytest.raises(capa.rules.InvalidRule, match="max-span"):
        _load_rule(rule)


@pytest.mark.parametrize("bad_span,rendered", [(0, "0"), (-1, "-1"), ("32", '"32"'), (1.5, "1.5"), (True, "true")])
def test_sequence_rejects_invalid_max_span(bad_span, rendered):
    rule = f"""
        rule:
            meta:
                name: bad span
                scopes:
                    static: unsupported
                    dynamic: thread
            features:
                - and:
                    - sequence:
                        - max-span: {rendered}
                        - api: CreateFileW
                        - api: WriteFile
    """
    with pytest.raises(capa.rules.InvalidRule, match="max-span"):
        _load_rule(rule)


def test_sequence_span_smaller_than_segment_count():
    rule = """
        rule:
            meta:
                name: tiny span
                scopes:
                    static: unsupported
                    dynamic: thread
            features:
                - and:
                    - sequence:
                        - max-span: 2
                        - api: A
                        - api: B
                        - api: C
    """
    with pytest.raises(capa.rules.InvalidRule, match="max-span"):
        _load_rule(rule)


def test_sequence_rejected_in_call_scope():
    rule = """
        rule:
            meta:
                name: call scope sequence
                scopes:
                    static: unsupported
                    dynamic: call
            features:
                - and:
                    - sequence:
                        - max-span: 4
                        - api: CreateFileW
                        - api: WriteFile
    """
    with pytest.raises(capa.rules.InvalidRule, match="sequence"):
        _load_rule(rule)


def test_sequence_rejected_in_span_scope():
    rule = """
        rule:
            meta:
                name: span scope sequence
                scopes:
                    static: unsupported
                    dynamic: span of calls
            features:
                - and:
                    - sequence:
                        - max-span: 4
                        - api: CreateFileW
                        - api: WriteFile
    """
    with pytest.raises(capa.rules.InvalidRule, match="sequence"):
        _load_rule(rule)


def test_sequence_rejected_in_static_flavor():
    rule = """
        rule:
            meta:
                name: static sequence
                scopes:
                    static: function
                    dynamic: unsupported
            features:
                - and:
                    - sequence:
                        - max-span: 4
                        - api: CreateFileW
                        - api: WriteFile
    """
    with pytest.raises(capa.rules.InvalidRule, match="sequence"):
        _load_rule(rule)


def test_top_level_sequence_rejected():
    rule = """
        rule:
            meta:
                name: top sequence
                scopes:
                    static: unsupported
                    dynamic: thread
            features:
                - sequence:
                    - max-span: 4
                    - api: CreateFileW
                    - api: WriteFile
    """
    with pytest.raises(capa.rules.InvalidRule, match="top level"):
        _load_rule(rule)


def test_sequence_dependency_must_be_call_scoped():
    rules = [
        _load_rule(
            """
            rule:
                meta:
                    name: thread dep
                    scopes:
                        static: unsupported
                        dynamic: thread
                features:
                    - api: WriteFile
            """
        ),
        _load_rule(
            """
            rule:
                meta:
                    name: bad sequence dep
                    scopes:
                        static: unsupported
                        dynamic: thread
                features:
                    - and:
                        - sequence:
                            - max-span: 4
                            - api: CreateFileW
                            - match: thread dep
            """
        ),
    ]
    with pytest.raises(capa.rules.InvalidRule, match="call-scoped"):
        capa.rules.RuleSet(rules)


def test_sequence_namespace_dependency_must_be_call_scoped():
    rules = [
        _load_rule(
            """
            rule:
                meta:
                    name: span dep
                    namespace: bad/ns
                    scopes:
                        static: unsupported
                        dynamic: span of calls
                features:
                    - api: WriteFile
            """
        ),
        _load_rule(
            """
            rule:
                meta:
                    name: bad sequence ns
                    scopes:
                        static: unsupported
                        dynamic: thread
                features:
                    - and:
                        - sequence:
                            - max-span: 4
                            - api: CreateFileW
                            - match: bad/ns
            """
        ),
    ]
    with pytest.raises(capa.rules.InvalidRule, match="call-scoped"):
        capa.rules.RuleSet(rules)


def test_sequence_derived_rule_is_hidden_from_scope_lists():
    rule = _load_rule(
        thread_sequence_rule(
            """\
                        - api: CreateFileW
                        - api: WriteFile
"""
        )
    )
    ruleset = capa.rules.RuleSet([rule])
    assert len(ruleset.sequence_rules) == 1
    derived = ruleset.sequence_rules[0]
    assert derived.is_sequence_rule()
    assert derived not in ruleset.thread_rules
    assert derived not in ruleset.span_of_calls_rules
    assert derived not in ruleset.call_rules
    # the parent now references the derived rule
    parent = ruleset[rule.name]
    deps = parent.get_dependencies(ruleset.rules_by_namespace)
    assert derived.name in deps


# ---------------------------------------------------------------------------
# ordered matching, span boundaries, and reporting
# ---------------------------------------------------------------------------


def _match(ruleset, extractor):
    return capa.capabilities.common.find_capabilities(ruleset, extractor, disable_progress=True)


def _sequence_matches(ruleset, capabilities, parent_rule):
    """
    return the matches of the sequence-derived rule generated for the given parent rule.

    the derived rule is hidden from scope lists and result documents, but carries
    one match per chain-ending call, including the ordered segment evidence.
    """
    derived_name = next(
        name
        for name in capabilities.matches
        if ruleset.rules[name].is_sequence_rule() and ruleset.rules[name].meta["capa/parent"] == parent_rule.name
    )
    return derived_name, capabilities.matches[derived_name]


def test_sequence_ordered_match_and_endpoint_reporting():
    rule = _load_rule(
        thread_sequence_rule(
            """\
                        - api: CreateFileW
                        - api: WriteFile
""",
            max_span=4,
        )
    )
    ruleset = capa.rules.RuleSet([rule])
    extractor = make_extractor({1: [(1, ["CreateFileW"]), (2, ["WriteFile"]), (3, ["WriteFile"])]})

    capabilities = _match(ruleset, extractor)
    _, sequence_results = _sequence_matches(ruleset, capabilities, rule)
    endpoints = [addr for addr, _ in sequence_results]

    # every call that can end a chain is reported, including the adjacent endpoint
    assert endpoints == [_call(1, 2), _call(1, 3)]


def test_sequence_requires_strictly_increasing_positions():
    rule = _load_rule(
        thread_sequence_rule(
            """\
                        - api: CreateFileW
                        - api: WriteFile
""",
            max_span=4,
        )
    )
    ruleset = capa.rules.RuleSet([rule])
    # both features at the very same call cannot form a two-segment chain
    extractor = make_extractor({1: [(1, ["CreateFileW", "WriteFile"])]})

    capabilities = _match(ruleset, extractor)
    assert rule.name not in capabilities.matches


def test_sequence_span_boundary():
    rule = _load_rule(
        thread_sequence_rule(
            """\
                        - api: CreateFileW
                        - api: WriteFile
""",
            max_span=3,
        )
    )
    ruleset = capa.rules.RuleSet([rule])

    # positions 0 and 3 -> difference 3, max-span 3 -> 3 < 3 is False
    extractor = make_extractor({1: [(1, ["CreateFileW"]), (2, ["X"]), (3, ["X"]), (4, ["WriteFile"])]})
    assert rule.name not in _match(ruleset, extractor).matches

    # positions 0 and 2 -> difference 2 < 3 -> match
    extractor = make_extractor({1: [(1, ["CreateFileW"]), (2, ["X"]), (3, ["WriteFile"])]})
    _, sequence_results = _sequence_matches(ruleset, _match(ruleset, extractor), rule)
    endpoints = [a for a, _ in sequence_results]
    assert endpoints == [_call(1, 3)]


def test_sequence_positions_independent_of_call_addresses():
    rule = _load_rule(
        thread_sequence_rule(
            """\
                        - api: CreateFileW
                        - api: WriteFile
""",
            max_span=4,
        )
    )
    ruleset = capa.rules.RuleSet([rule])

    # the extractor yields call id 10 before id 3, so traversal positions are
    # 0 then 1 even though the address ids decrease. the chain must follow the
    # traversal order, not the address order.
    class ReversedCallExtractor(capa.features.extractors.null.NullDynamicFeatureExtractor):
        def get_calls(self, ph, th):
            calls = list(super().get_calls(ph, th))
            # yield the higher-id call first
            return list(reversed(calls))

    base = make_extractor({1: [(10, ["CreateFileW"]), (3, ["WriteFile"])]})
    extractor = ReversedCallExtractor(
        base_address=base.base_address,
        sample_hashes=base.sample_hashes,
        global_features=base.global_features,
        file_features=base.file_features,
        processes=base.processes,
    )

    _, sequence_results = _sequence_matches(ruleset, _match(ruleset, extractor), rule)
    endpoints = [a for a, _ in sequence_results]
    # the chain ends at the second traversed call, which has address id 3
    assert endpoints == [_call(1, 3)]


def test_sequence_does_not_cross_threads_or_processes():
    rule = _load_rule(
        thread_sequence_rule(
            """\
                        - api: CreateFileW
                        - api: WriteFile
""",
            max_span=8,
        )
    )
    ruleset = capa.rules.RuleSet([rule])

    extractor = make_extractor({
        1: [(1, ["CreateFileW"])],
        2: [(2, ["WriteFile"])],
    })
    assert rule.name not in _match(ruleset, extractor).matches


def test_sequence_selects_lexicographically_smallest_tuple_and_records_evidence():
    rule = _load_rule(
        thread_sequence_rule(
            """\
                        - api: CreateFileW
                        - api: WriteFile
""",
            max_span=6,
        )
    )
    ruleset = capa.rules.RuleSet([rule])
    extractor = make_extractor({
        1: [(1, ["CreateFileW"]), (2, ["CreateFileW"]), (3, ["WriteFile"]), (4, ["WriteFile"])]
    })

    capabilities = _match(ruleset, extractor)
    _, sequence_results = _sequence_matches(ruleset, capabilities, rule)
    matches = dict(sequence_results)

    # the chain ending at call 4 must select positions (0, 3), not (1, 3):
    # the segment children carry the ordered call locations of the chosen chain.
    result_at_4 = matches[_call(1, 4)]
    assert isinstance(result_at_4.statement, ceng.Sequence)
    capa.capabilities.dynamic.materialize_sequence_results(capabilities.matches, ruleset)
    segment_results = result_at_4.segment_results
    ordered_calls = [next(iter(r.locations)) for r in segment_results]
    assert ordered_calls == [_call(1, 1), _call(1, 4)]

    # each segment carries its own condition evidence from one call
    assert len(segment_results) == 2
    assert bool(segment_results[0]) and bool(segment_results[1])
    assert segment_results[0].locations == frozenset([_call(1, 1)])
    assert segment_results[1].locations == frozenset([_call(1, 4)])


def test_sequence_match_evidence_in_result_document():
    rule = capa.rules.Rule.from_yaml(
        textwrap.dedent(
            """
            rule:
                meta:
                    name: documented chain
                    authors:
                        - test
                    scopes:
                        static: unsupported
                        dynamic: thread
                features:
                    - and:
                        - sequence:
                            - max-span: 4
                            - api: CreateFileW
                            - api: WriteFile
            """
        )
    )
    ruleset = capa.rules.RuleSet([rule])
    extractor = make_extractor({1: [(1, ["CreateFileW"]), (2, ["WriteFile"])]})

    capabilities = _match(ruleset, extractor)

    meta = capa.loader.collect_metadata(
        [],
        Path("/nonexistent/sample.exe"),
        "auto",
        [],
        extractor,
        capabilities,
    )
    document = ResultDocument.from_capa(meta, ruleset, capabilities.matches)

    rule_doc = document.rules[rule.name]
    assert len(rule_doc.matches) == 1
    match = rule_doc.matches[0][1]
    sequence_match = next(
        node for node in _walk_statement_nodes(match) if isinstance(node.node.statement, SequenceStatement)
    )
    sequence_node = sequence_match.node.statement
    assert sequence_node.max_span == 4
    # the parent thread rule itself has no call locations;
    # the spliced sequence evidence identifies the ordered calls.
    assert match.locations == ()
    # the sequence node itself records the ordered chain (one call per segment).
    assert [loc.to_capa() for loc in sequence_match.locations] == [_call(1, 1), _call(1, 2)]
    segment_nodes = sequence_match.children
    assert len(segment_nodes) == 2
    assert segment_nodes[0].locations[0].to_capa() == _call(1, 1)
    assert segment_nodes[1].locations[0].to_capa() == _call(1, 2)


def _walk_statement_nodes(match):
    from capa.render.result_document import StatementNode

    if isinstance(match.node, StatementNode):
        yield match
    for child in match.children:
        yield from _walk_statement_nodes(child)


def test_thread_rule_consumes_sequence_match_reference():
    rules = [
        _load_rule(
            """
            rule:
                meta:
                    name: write call
                    scopes:
                        static: unsupported
                        dynamic: call
                features:
                    - api: WriteFile
            """
        ),
        _load_rule(
            thread_sequence_rule(
                """\
                        - api: CreateFileW
                        - match: write call
""",
                name="chain with call match",
                max_span=4,
            )
        ),
        _load_rule(
            """
            rule:
                meta:
                    name: thread consumer
                    scopes:
                        static: unsupported
                        dynamic: thread
                features:
                    - and:
                        - match: chain with call match
                        - string: thread-wide
            """
        ),
    ]
    ruleset = capa.rules.RuleSet(rules)
    addr1 = _call(1, 1)
    extractor = capa.features.extractors.null.NullDynamicFeatureExtractor(
        base_address=capa.features.address.NO_ADDRESS,
        sample_hashes=SAMPLE_HASHES,
        global_features=[],
        file_features=[],
        processes={
            ProcessAddress(pid=1): capa.features.extractors.null.ProcessFeatures(
                name="sample.exe",
                features=[],
                threads={
                    _thread(1): capa.features.extractors.null.ThreadFeatures(
                        features=[
                            (
                                _thread(1),
                                capa.features.common.String("thread-wide"),
                            )
                        ],
                        calls={
                            addr1: capa.features.extractors.null.CallFeatures(
                                name="call-1", features=[(addr1, capa.features.insn.API("CreateFileW"))]
                            ),
                            _call(1, 2): capa.features.extractors.null.CallFeatures(
                                name="call-2",
                                features=[(_call(1, 2), capa.features.insn.API("WriteFile"))],
                            ),
                        },
                    )
                },
            )
        },
    )

    capabilities = _match(ruleset, extractor)
    assert "thread consumer" in capabilities.matches
    assert "chain with call match" in capabilities.matches


# ---------------------------------------------------------------------------
# freeze roundtrip
# ---------------------------------------------------------------------------


def test_sequence_results_stable_across_freeze_roundtrip():
    rule = _load_rule(
        thread_sequence_rule(
            """\
                        - api: CreateFileW
                        - api: WriteFile
                        - api: CloseHandle
""",
            name="frozen chain",
            max_span=8,
        )
    )
    ruleset = capa.rules.RuleSet([rule])
    extractor = make_extractor({
        1: [
            (1, ["CreateFileW"]),
            (2, ["X"]),
            (3, ["WriteFile"]),
            (4, ["X"]),
            (5, ["CloseHandle"]),
        ]
    })

    before = _match(ruleset, extractor)

    blob = capa.features.freeze.dump(extractor)
    reloaded = capa.features.freeze.load(blob)
    after = _match(ruleset, reloaded)

    def endpoints(capabilities):
        _, sequence_results = _sequence_matches(ruleset, capabilities, rule)
        return sorted(a for a, _ in sequence_results)

    assert endpoints(before) == endpoints(after) == [_call(1, 5)]

    def evidence(capabilities):
        _, sequence_results = _sequence_matches(ruleset, capabilities, rule)
        capa.capabilities.dynamic.materialize_sequence_results(capabilities.matches, ruleset)
        seq = sequence_results[0][1]
        return [list(r.locations) for r in seq.segment_results]

    assert evidence(before) == evidence(after)


# ---------------------------------------------------------------------------
# memory budget: 20000 identical calls, 8 segments, max-span 32
# ---------------------------------------------------------------------------


def test_sequence_hammering_memory_budget():
    n_calls = 20000
    max_span = 32

    segments = "\n".join("                        - api: VirtualAlloc\n" for _ in range(8))
    rule = _load_rule(thread_sequence_rule(segments, name="hammered chain", max_span=max_span))
    ruleset = capa.rules.RuleSet([rule])
    extractor = make_extractor({1: [(i + 1, ["VirtualAlloc"]) for i in range(n_calls)]})

    # inputs and rule are built before measurement starts.
    tracemalloc.start()
    try:
        baseline = tracemalloc.take_snapshot()

        capabilities = capa.capabilities.common.find_capabilities(ruleset, extractor, disable_progress=True)
        _, sequence_results = _sequence_matches(ruleset, capabilities, rule)
        n_sequence_matches = len(sequence_results)
        endpoint_addresses = [addr for addr, _ in sequence_results]
        # the lazy chain results are the returned results; they keep only the
        # small position tuple and share the bounded evidence cache.
        # touch the lazy fields to ensure they are fully allocated.
        chain_lengths = [len(r.sequence_positions) for _a, r in sequence_results]
        # the parent thread rule contributes one more (hidden) match entry
        n_matches = sum(len(res) for res in capabilities.matches.values())

        peak = tracemalloc.take_snapshot()
    finally:
        tracemalloc.stop()

    assert all(length == 8 for length in chain_lengths)

    # one report per call that can end an 8-segment chain
    assert n_sequence_matches == n_calls - 7
    assert len(endpoint_addresses) == n_calls - 7
    assert n_matches == n_calls - 6

    growth = sum(stat.size_diff for stat in peak.compare_to(baseline, "lineno"))
    assert growth <= 64 * 1024 * 1024, f"peak memory growth {growth} bytes exceeds 64 MiB"
