# Copyright 2023 Google LLC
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

import time
import logging
import itertools
import collections
from typing import Optional
from dataclasses import dataclass

import capa.engine
import capa.helpers
import capa.uncertainty
import capa.features.freeze as frz
import capa.render.result_document as rdoc
from capa.rules import Scope, RuleSet
from capa.engine import FeatureSet, MatchResults
from capa.features.address import NO_ADDRESS
from capa.capabilities.common import Capabilities
from capa.features.extractors.base_extractor import BBHandle, InsnHandle, FunctionHandle, StaticFeatureExtractor

logger = logging.getLogger(__name__)


@dataclass
class InstructionCapabilities:
    features: FeatureSet
    matches: MatchResults


def _verdict_entries(
    ruleset: RuleSet, outcome: capa.uncertainty.UncertainOutcome, addr
) -> list[tuple[str, object, object]]:
    """(rule name, address, verdict) triples for the non-subscope rules of an outcome."""
    return [
        (rule_name, addr, outcome.verdicts[rule_name])
        for rule_name in sorted(outcome.verdicts)
        if not ruleset.rules[rule_name].is_subscope_rule()
    ]


def _definite_matches(
    ruleset: RuleSet,
    features: FeatureSet,
    addr,
    outcome: capa.uncertainty.UncertainOutcome,
) -> MatchResults:
    """
    turn a three-valued outcome into the classic match structure, keeping only
    rules that match under *every* completion.

    definite-match rules are re-evaluated without short circuiting against the
    maximally permissive completion (all suspicious occurrences kept), which is
    a real completion and therefore yields a valid Result tree. definite
    no-match and undecided rules never appear here.
    """
    matches: MatchResults = collections.defaultdict(list)
    definite = [
        rule_name
        for rule_name, verdict in outcome.verdicts.items()
        if verdict.verdict is capa.uncertainty.Verdict.DEFINITE_MATCH
    ]
    if not definite:
        return matches

    # _definite_matches is only reached on the three-valued path, where evidence is retained.
    assert outcome.evidence is not None
    completed = capa.uncertainty.materialize_completion(
        features,
        outcome.evidence,
        frozenset(occurrence.id for occurrence in outcome.evidence.occurrences),
    )

    for rule_name in definite:
        rule = ruleset.rules[rule_name]
        result = rule.evaluate(completed, short_circuit=False)
        assert bool(result) is True
        matches[rule_name].append((addr, result))

    return matches


def find_instruction_capabilities(
    ruleset: RuleSet,
    extractor: StaticFeatureExtractor,
    f: FunctionHandle,
    bb: BBHandle,
    insn: InsnHandle,
    suspicious_evidence: Optional[capa.uncertainty.SuspiciousEvidence] = None,
    max_support: Optional[int] = None,
) -> tuple[InstructionCapabilities, Optional[list[tuple[str, object, object]]]]:
    """
    find matches for the given rules for the given instruction.

    returns the capabilities plus, when suspicious evidence was supplied,
    ``(rule name, address, verdict)`` triples for every non-subscope candidate rule.
    """
    # all features found for the instruction.
    features: FeatureSet = collections.defaultdict(set)

    for feature, addr in itertools.chain(
        extractor.extract_insn_features(f, bb, insn), extractor.extract_global_features()
    ):
        features[feature].add(addr)

    if suspicious_evidence is None:
        # matches found at this instruction.
        _, matches = ruleset.match(Scope.INSTRUCTION, features, insn.address)

        for rule_name, res in matches.items():
            rule = ruleset[rule_name]
            for addr, _ in res:
                capa.engine.index_rule_matches(features, rule, [addr])

        return InstructionCapabilities(features, matches), None

    outcome = ruleset.match_uncertain(
        Scope.INSTRUCTION, features, insn.address, suspicious_evidence, max_support=max_support
    )
    matches = _definite_matches(ruleset, features, insn.address, outcome)
    return InstructionCapabilities(features, matches), _verdict_entries(ruleset, outcome, insn.address)


@dataclass
class BasicBlockCapabilities:
    features: FeatureSet
    basic_block_matches: MatchResults
    instruction_matches: MatchResults


def find_basic_block_capabilities(
    ruleset: RuleSet,
    extractor: StaticFeatureExtractor,
    f: FunctionHandle,
    bb: BBHandle,
    suspicious_evidence: Optional[capa.uncertainty.SuspiciousEvidence] = None,
    max_support: Optional[int] = None,
) -> tuple[BasicBlockCapabilities, Optional[list[tuple[str, object, object]]]]:
    """
    find matches for the given rules within the given basic block.
    """
    # all features found within this basic block,
    # includes features found within instructions.
    features: FeatureSet = collections.defaultdict(set)

    # matches found at the instruction scope.
    # might be found at different instructions, that's ok.
    insn_matches: MatchResults = collections.defaultdict(list)
    uncertain_entries: list[tuple[str, object, object]] = []

    for insn in extractor.get_instructions(f, bb):
        instruction_capabilities, insn_uncertain = find_instruction_capabilities(
            ruleset, extractor, f, bb, insn, suspicious_evidence=suspicious_evidence, max_support=max_support
        )
        for feature, vas in instruction_capabilities.features.items():
            features[feature].update(vas)

        for rule_name, res in instruction_capabilities.matches.items():
            insn_matches[rule_name].extend(res)
        if insn_uncertain is not None:
            uncertain_entries.extend(insn_uncertain)

    for feature, va in itertools.chain(
        extractor.extract_basic_block_features(f, bb), extractor.extract_global_features()
    ):
        features[feature].add(va)

    if suspicious_evidence is None:
        # matches found within this basic block.
        _, matches = ruleset.match(Scope.BASIC_BLOCK, features, bb.address)

        for rule_name, res in matches.items():
            rule = ruleset[rule_name]
            for va, _ in res:
                capa.engine.index_rule_matches(features, rule, [va])

        return BasicBlockCapabilities(features, matches, insn_matches), None

    outcome = ruleset.match_uncertain(
        Scope.BASIC_BLOCK, features, bb.address, suspicious_evidence, max_support=max_support
    )
    matches = _definite_matches(ruleset, features, bb.address, outcome)
    uncertain_entries.extend(_verdict_entries(ruleset, outcome, bb.address))
    return BasicBlockCapabilities(features, matches, insn_matches), uncertain_entries


@dataclass
class CodeCapabilities:
    function_matches: MatchResults
    basic_block_matches: MatchResults
    instruction_matches: MatchResults
    feature_count: int


def find_code_capabilities(
    ruleset: RuleSet,
    extractor: StaticFeatureExtractor,
    fh: FunctionHandle,
    suspicious_evidence: Optional[capa.uncertainty.SuspiciousEvidence] = None,
    max_support: Optional[int] = None,
) -> tuple[CodeCapabilities, Optional[list[tuple[str, object, object]]]]:
    """
    find matches for the given rules within the given function.
    """
    # all features found within this function,
    # includes features found within basic blocks (and instructions).
    function_features: FeatureSet = collections.defaultdict(set)

    # matches found at the basic block scope.
    # might be found at different basic blocks, that's ok.
    bb_matches: MatchResults = collections.defaultdict(list)

    # matches found at the instruction scope.
    # might be found at different instructions, that's ok.
    insn_matches: MatchResults = collections.defaultdict(list)
    uncertain_entries: list[tuple[str, object, object]] = []

    for bb in extractor.get_basic_blocks(fh):
        basic_block_capabilities, bb_uncertain = find_basic_block_capabilities(
            ruleset, extractor, fh, bb, suspicious_evidence=suspicious_evidence, max_support=max_support
        )
        for feature, vas in basic_block_capabilities.features.items():
            function_features[feature].update(vas)

        for rule_name, res in basic_block_capabilities.basic_block_matches.items():
            bb_matches[rule_name].extend(res)

        for rule_name, res in basic_block_capabilities.instruction_matches.items():
            insn_matches[rule_name].extend(res)

        if bb_uncertain is not None:
            uncertain_entries.extend(bb_uncertain)

    for feature, va in itertools.chain(extractor.extract_function_features(fh), extractor.extract_global_features()):
        function_features[feature].add(va)

    if suspicious_evidence is None:
        _, function_matches = ruleset.match(Scope.FUNCTION, function_features, fh.address)
        return CodeCapabilities(function_matches, bb_matches, insn_matches, len(function_features)), None

    outcome = ruleset.match_uncertain(
        Scope.FUNCTION, function_features, fh.address, suspicious_evidence, max_support=max_support
    )
    function_matches = _definite_matches(ruleset, function_features, fh.address, outcome)
    uncertain_entries.extend(_verdict_entries(ruleset, outcome, fh.address))
    return (
        CodeCapabilities(function_matches, bb_matches, insn_matches, len(function_features)),
        uncertain_entries,
    )


def find_static_capabilities(
    ruleset: RuleSet,
    extractor: StaticFeatureExtractor,
    disable_progress: bool = False,
    suspicious_evidence: Optional[capa.uncertainty.SuspiciousEvidence] = None,
    max_support: Optional[int] = None,
) -> Capabilities:
    all_function_matches: MatchResults = collections.defaultdict(list)
    all_bb_matches: MatchResults = collections.defaultdict(list)
    all_insn_matches: MatchResults = collections.defaultdict(list)
    # rule name -> [(address, RuleVerdict)] across every scope location.
    all_uncertain: dict[str, list] = collections.defaultdict(list)

    # Accumulate into lists to avoid O(n²) tuple concatenation.
    # Tuples are immutable, so `t += (x,)` copies the entire tuple each time.
    # For binaries with thousands of functions this becomes quadratic in memory work.
    function_feature_counts: list[rdoc.FunctionFeatureCount] = []
    library_functions_list: list[rdoc.LibraryFunction] = []

    assert isinstance(extractor, StaticFeatureExtractor)
    functions: list[FunctionHandle] = list(extractor.get_functions())
    n_funcs: int = len(functions)
    n_libs: int = 0
    percentage: float = 0

    with capa.helpers.CapaProgressBar(
        console=capa.helpers.log_console, transient=True, disable=disable_progress
    ) as pbar:
        task = pbar.add_task(
            "matching", total=n_funcs, unit="functions", postfix=f"skipped {n_libs} library functions, {percentage}%"
        )
        for f in functions:
            t0 = time.time()
            if extractor.is_library_function(f.address):
                function_name = extractor.get_function_name(f.address)
                logger.debug("skipping library function 0x%x (%s)", f.address, function_name)
                library_functions_list.append(
                    rdoc.LibraryFunction(address=frz.Address.from_capa(f.address), name=function_name)
                )
                n_libs = len(library_functions_list)
                percentage = round(100 * (n_libs / n_funcs))
                pbar.update(task, postfix=f"skipped {n_libs} library functions, {percentage}%")
                pbar.advance(task)
                continue

            code_capabilities, uncertain_entries = find_code_capabilities(
                ruleset,
                extractor,
                f,
                suspicious_evidence=suspicious_evidence,
                max_support=max_support,
            )
            function_feature_counts.append(
                rdoc.FunctionFeatureCount(
                    address=frz.Address.from_capa(f.address), count=code_capabilities.feature_count
                )
            )
            t1 = time.time()

            match_count = 0
            for name, matches_ in itertools.chain(
                code_capabilities.function_matches.items(),
                code_capabilities.basic_block_matches.items(),
                code_capabilities.instruction_matches.items(),
            ):
                if not ruleset.rules[name].is_subscope_rule():
                    match_count += len(matches_)

            logger.debug(
                "analyzed function 0x%x and extracted %d features, %d matches in %0.02fs",
                f.address,
                code_capabilities.feature_count,
                match_count,
                t1 - t0,
            )

            for rule_name, res in code_capabilities.function_matches.items():
                all_function_matches[rule_name].extend(res)
            for rule_name, res in code_capabilities.basic_block_matches.items():
                all_bb_matches[rule_name].extend(res)
            for rule_name, res in code_capabilities.instruction_matches.items():
                all_insn_matches[rule_name].extend(res)
            if uncertain_entries is not None:
                for rule_name, address, verdict in uncertain_entries:
                    all_uncertain[rule_name].append((address, verdict))

            pbar.advance(task)

    # collection of features that captures the rule matches within function, BB, and instruction scopes.
    # mapping from feature (matched rule) to set of addresses at which it matched.
    function_and_lower_features: FeatureSet = collections.defaultdict(set)
    for rule_name, results in itertools.chain(
        all_function_matches.items(), all_bb_matches.items(), all_insn_matches.items()
    ):
        locations = {p[0] for p in results}
        rule = ruleset[rule_name]
        capa.engine.index_rule_matches(function_and_lower_features, rule, locations)

    file_capabilities = _find_file_capabilities(
        ruleset, extractor, function_and_lower_features, suspicious_evidence, max_support
    )
    for rule_name, address, verdict in file_capabilities.uncertain:
        all_uncertain[rule_name].append((address, verdict))

    feature_counts = rdoc.StaticFeatureCounts(
        file=file_capabilities.feature_count,
        functions=tuple(function_feature_counts),
    )

    matches: MatchResults = dict(
        itertools.chain(
            # each rule exists in exactly one scope,
            # so there won't be any overlap among these following MatchResults,
            # and we can merge the dictionaries naively.
            all_insn_matches.items(),
            all_bb_matches.items(),
            all_function_matches.items(),
            file_capabilities.matches.items(),
        )
    )

    return Capabilities(
        matches,
        feature_counts,
        tuple(library_functions_list),
        uncertain_verdicts=dict(all_uncertain) if suspicious_evidence is not None else None,
        suspicious_evidence=suspicious_evidence,
        # record the effective solving budget so a report can be re-solved identically.
        max_support=(max_support if max_support is not None else capa.uncertainty.DEFAULT_MAX_SUPPORT)
        if suspicious_evidence is not None
        else None,
    )


@dataclass
class _FileCapabilities:
    features: FeatureSet
    matches: MatchResults
    feature_count: int
    uncertain: list[tuple[str, object, object]]


def _find_file_capabilities(
    ruleset: RuleSet,
    extractor: StaticFeatureExtractor,
    function_features: FeatureSet,
    suspicious_evidence: Optional[capa.uncertainty.SuspiciousEvidence],
    max_support: Optional[int],
) -> _FileCapabilities:
    """file-scope matching, optionally three-valued."""
    file_features: FeatureSet = collections.defaultdict(set)

    for feature, va in itertools.chain(extractor.extract_file_features(), extractor.extract_global_features()):
        # not all file features may have virtual addresses.
        # if not, then at least ensure the feature shows up in the index.
        # the set of addresses will still be empty.
        if va is NO_ADDRESS:
            if feature not in file_features:
                file_features[feature] = set()
        else:
            file_features[feature].add(va)

    logger.debug("analyzed file and extracted %d features", len(file_features))
    file_features.update(function_features)

    if suspicious_evidence is None:
        features, matches = ruleset.match(Scope.FILE, file_features, NO_ADDRESS)
        return _FileCapabilities(features, matches, len(file_features), [])

    outcome = ruleset.match_uncertain(
        Scope.FILE, file_features, NO_ADDRESS, suspicious_evidence, max_support=max_support
    )
    matches = _definite_matches(ruleset, file_features, NO_ADDRESS, outcome)
    return _FileCapabilities(file_features, matches, len(file_features), _verdict_entries(ruleset, outcome, NO_ADDRESS))
