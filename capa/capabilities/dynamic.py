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

import logging
import itertools
import collections
from typing import Optional
from dataclasses import dataclass

import capa.engine
import capa.helpers
import capa.features.freeze as frz
import capa.render.result_document as rdoc
from capa.rules import Scope, RuleSet
from capa.engine import FeatureSet, MatchResults
from capa.features.common import Result
from capa.features.address import _NoAddress
from capa.capabilities.common import Capabilities, find_file_capabilities
from capa.features.extractors.base_extractor import CallHandle, ThreadHandle, ProcessHandle, DynamicFeatureExtractor

logger = logging.getLogger(__name__)


# The number of calls that make up a span of calls.
#
# The larger this is, the more calls are grouped together to match rule logic.
# This means a longer chain can be recognized; however, its a bit more expensive.
SPAN_SIZE = 20


@dataclass
class CallCapabilities:
    features: FeatureSet
    matches: MatchResults


def find_call_capabilities(
    ruleset: RuleSet, extractor: DynamicFeatureExtractor, ph: ProcessHandle, th: ThreadHandle, ch: CallHandle
) -> CallCapabilities:
    """
    find matches for the given rules for the given call.
    """
    # all features found for the call.
    features: FeatureSet = collections.defaultdict(set)

    for feature, addr in itertools.chain(
        extractor.extract_call_features(ph, th, ch), extractor.extract_global_features()
    ):
        features[feature].add(addr)

    # matches found at this thread.
    _, matches = ruleset.match(Scope.CALL, features, ch.address)

    for rule_name, res in matches.items():
        rule = ruleset[rule_name]
        for addr, _ in res:
            capa.engine.index_rule_matches(features, rule, [addr])

    return CallCapabilities(features, matches)


@dataclass
class ThreadCapabilities:
    features: FeatureSet
    thread_matches: MatchResults
    span_matches: MatchResults
    sequence_matches: MatchResults
    call_matches: MatchResults


class SpanOfCallsMatcher:
    def __init__(self, ruleset: RuleSet):
        super().__init__()
        self.ruleset = ruleset

        # matches found at the span scope.
        self.matches: MatchResults = collections.defaultdict(list)

        # We match spans as the sliding window of calls with size SPAN_SIZE.
        #
        # For each call, we consider the window of SPAN_SIZE calls leading up to it,
        #  merging all their features and doing a match.
        #
        # We track these features in two data structures:
        #   1. a deque of those features found in the prior calls.
        #      We'll append to it, and as it grows larger than SPAN_SIZE, the oldest items are removed.
        #   2. a live set of features seen in the span.
        #      As we pop from the deque, we remove features from the current set,
        #      and as we push to the deque, we insert features to the current set.
        # With this approach, our algorithm performance is independent of SPAN_SIZE.
        # The naive algorithm, of merging all the trailing feature sets at each call, is dependent upon SPAN_SIZE
        # (that is, runtime gets slower the larger SPAN_SIZE is).
        self.current_feature_sets: collections.deque[FeatureSet] = collections.deque(maxlen=SPAN_SIZE)
        self.current_features: FeatureSet = collections.defaultdict(set)

        # the names of rules matched at the last span,
        # so that we can deduplicate long strings of the same matches.
        self.last_span_matches: set[str] = set()

    def next(self, ch: CallHandle, call_features: FeatureSet):
        # As we add items to the end of the deque, overflow and drop the oldest items (at the left end).
        # While we could rely on `deque.append` with `maxlen` set (which we provide above),
        # we want to use the dropped item first, to remove the old features, so we manually pop it here.
        if len(self.current_feature_sets) == SPAN_SIZE:
            overflowing_feature_set = self.current_feature_sets.popleft()

            for feature, vas in overflowing_feature_set.items():
                if len(vas) == 1 and isinstance(next(iter(vas)), _NoAddress):
                    # `vas == { NO_ADDRESS }` without the garbage.
                    #
                    # ignore the common case of global features getting added/removed/trimmed repeatedly,
                    # like arch/os/format.
                    continue

                self.current_features[feature] -= vas
                if not self.current_features[feature]:
                    del self.current_features[feature]

        # update the deque and set of features with the latest call's worth of features.
        self.current_feature_sets.append(call_features)
        for feature, vas in call_features.items():
            self.current_features[feature] |= vas

        _, matches = self.ruleset.match(Scope.SPAN_OF_CALLS, self.current_features, ch.address)

        newly_encountered_rules = set(matches.keys()) - self.last_span_matches

        # don't emit match results for rules seen during the immediately preceeding spans.
        #
        # This means that we won't emit duplicate matches when there are multiple spans
        #  that overlap a single matching event.
        # It also handles the case of a tight loop containing matched logic;
        #  only the first match will be recorded.
        #
        # In theory, this means the result document doesn't have *every* possible match location,
        # but in practice, humans will only be interested in the first handful anyways.
        suppressed_rules = set(self.last_span_matches)

        # however, if a newly encountered rule depends on a suppressed rule,
        # don't suppress that rule match, or we won't be able to reconstruct the vverbose output.
        # see: https://github.com/mandiant/capa/pull/2532#issuecomment-2548508130
        for new_rule in newly_encountered_rules:
            suppressed_rules -= set(self.ruleset.rules[new_rule].get_dependencies(self.ruleset.rules_by_namespace))

        for rule_name, res in matches.items():
            if rule_name in suppressed_rules:
                continue
            self.matches[rule_name].extend(res)

        self.last_span_matches = set(matches.keys())


@dataclass
class _SequencePrefix:
    """
    one partial chain of a sequence rule, ending at some segment index.

    `positions` is the strictly increasing tuple of call positions (zero-based,
    per thread traversal order) occupied by the chain so far. the first element
    is the chain's first position; the last element is its ending position.
    """

    positions: tuple[int, ...]


class _LazySequenceResult(Result):
    """
    a memory-light match for a complete sequence chain.

    instead of carrying one fully-evaluated segment Result per segment (each with
    its own location frozenset) for every endpoint, this holds the chosen position
    tuple. the real evidence tree is materialized once, on demand, via
    :meth:`materialize`; until then the object still behaves as a successful
    boolean Result, so existing matching logic is unaffected.

    this keeps the incremental cost of a long stream of matches small: one small
    position tuple per endpoint plus a bounded, shared evidence cache.
    """

    def __init__(self, sequence, positions: tuple[int, ...], segment_addresses: tuple, evidence_cache: dict):
        super().__init__(True, sequence, [], locations=set())
        self.sequence_positions = positions
        # the call address that satisfied each segment, in segment order.
        self.sequence_segment_addresses = segment_addresses
        # rolling, bounded cache that still holds the segment Result when the
        # match is recent; entries may have been evicted for older matches.
        self._evidence_cache = evidence_cache
        self._materialized_children: Optional[list[Result]] = None

    def materialize(self, segment_result_lookup) -> Result:
        """
        build (once) the ordered segment-result evidence tree for this chain.

        args:
          segment_result_lookup: callable mapping a segment index and its call
            address to the fully evaluated segment Result at that call.
        """
        if self._materialized_children is None:
            self._materialized_children = [
                segment_result_lookup(j, address) for j, address in enumerate(self.sequence_segment_addresses)
            ]
            self.children = self._materialized_children
        return self

    @property
    def segment_results(self) -> list[Result]:
        if self._materialized_children is None:
            raise RuntimeError("sequence result has not been materialized")
        return self._materialized_children


def materialize_sequence_results(matches: MatchResults, ruleset: RuleSet) -> None:
    """
    expand every lazy sequence match in the given match results into its full
    evidence tree, in place. call this before rendering a result document or
    otherwise inspecting sequence evidence.

    a segment Result still held in the matcher's rolling cache is reused; for an
    older match whose cache entry was evicted, a successful Result carrying the
    segment's call location is reconstructed.
    """
    for rule_name, results in matches.items():
        if rule_name not in ruleset or not ruleset[rule_name].is_sequence_rule():
            continue

        rule = ruleset[rule_name]
        sequence = rule.statement
        assert isinstance(sequence, capa.engine.Sequence)

        for _address, result in results:
            if not isinstance(result, _LazySequenceResult):
                continue

            def lookup(
                segment_index: int,
                segment_address,
                _result=result,
                _segments=sequence.segments,
            ):
                position = _result.sequence_positions[segment_index]
                cached = _result._evidence_cache.get((segment_index, position))
                if cached is not None:
                    return cached
                # the cache entry was evicted; the segment is known to have matched
                # at this call, so reconstruct a successful Result with its location.
                return Result(True, _segments[segment_index], [], locations={segment_address})

            result.materialize(lookup)


class SequenceMatcher:
    """
    match the ruleset's sequence-derived rules against an ordered stream of calls
    within a single thread.

    calls are numbered from zero in the order yielded by the extractor
    (which may differ from call addresses). a chain for a sequence of N segments
    requires strictly increasing positions ``p0 < p1 < ... < pN-1`` with
    ``pN-1 - p0 < max_span``; each segment is evaluated against exactly one call.

    for every call that can end a complete chain, one match is recorded at the
    ending call's address. when multiple chains end at the same call, the chain
    with the lexicographically smallest position tuple is selected.

    for each segment we retain, per first position, the lexicographically smallest
    chain starting there. that chain also has the smallest ending position, so it
    is extendable whenever any chain with the same first position is, and it always
    yields the smallest extension. retaining one chain per first position keeps the
    working set bounded by ``max_span`` per segment, independent of the number of
    calls processed.
    """

    def __init__(self, ruleset: RuleSet):
        super().__init__()
        self.ruleset = ruleset
        # rule name -> list of (ending call address, sequence Result)
        self.matches: MatchResults = collections.defaultdict(list)

        # rule name -> one ordered dict per segment index,
        # mapping first position -> smallest _SequencePrefix starting there.
        # first positions are inserted in increasing order, so expired entries
        # can be dropped from the front.
        self._prefixes: dict[str, list[collections.OrderedDict]] = {
            rule.name: [collections.OrderedDict() for _ in rule.statement.segments] for rule in ruleset.sequence_rules
        }

        # rule name -> fully-evaluated segment evidence keyed by
        # (segment index, call position). a segment condition is evaluated at most
        # once per call while the call remains within the span window; entries for
        # positions that leave the window are evicted, keeping the cache bounded.
        self._evidence: dict[str, dict[tuple[int, int], Result]] = {rule.name: {} for rule in ruleset.sequence_rules}
        # rule name -> call address keyed by traversal position, kept for the same
        # rolling window so a lazy result can name the call behind each segment.
        self._address_by_position: dict[str, collections.OrderedDict] = {
            rule.name: collections.OrderedDict() for rule in ruleset.sequence_rules
        }

    def next(self, position: int, ch: CallHandle, call_features: FeatureSet):
        """
        evaluate the given call (at the given zero-based thread-local position)
        against every sequence rule.
        """
        for rule in self.ruleset.sequence_rules:
            sequence = rule.statement
            assert isinstance(sequence, capa.engine.Sequence)
            segments = sequence.segments
            max_span = sequence.max_span
            prefixes_by_segment = self._prefixes[rule.name]
            evidence_cache = self._evidence[rule.name]
            address_by_position = self._address_by_position[rule.name]
            address_by_position[position] = ch.address

            # which segments match at this single call (each evaluated only once).
            matched_segments: set[int] = set()
            for j, segment in enumerate(segments):
                if segment.evaluate(call_features, short_circuit=True):
                    evidence_cache[(j, position)] = segment.evaluate(call_features, short_circuit=False)
                    matched_segments.add(j)

            if not matched_segments:
                continue

            new_prefixes: list[tuple[int, _SequencePrefix]] = []

            for j in sorted(matched_segments):
                if j == 0:
                    # a chain can (re)start at this call for every first position value,
                    # but the first position here is exactly the current position.
                    new_prefixes.append((position, _SequencePrefix((position,))))
                    continue

                # extend the retained smallest chain for every first position
                # whose span window still reaches the current call.
                previous = prefixes_by_segment[j - 1]
                for first, prefix in previous.items():
                    if position - first >= max_span:
                        # inserted in increasing first-position order, so once one
                        # fails the span check every later first is still worth
                        # checking (they have larger first positions and may fit);
                        # do not break, just skip this expired entry.
                        continue

                    if prefix.positions[-1] >= position:
                        # ending position must be strictly before the current call.
                        # the retained chain for a first position has the smallest
                        # ending among chains with that first, so if it does not
                        # fit, no other chain for that first position would either.
                        continue

                    new_prefixes.append((first, _SequencePrefix(prefix.positions + (position,))))

            # commit the new prefixes after all segments were considered,
            # so a segment never matches against the current call twice.
            # for each first position, keep only the smallest chain (insertion
            # order means a retained entry, if any, ends earlier and is smaller).
            complete_chains: list[_SequencePrefix] = []
            for first, prefix in new_prefixes:
                segment_index = len(prefix.positions) - 1
                bucket = prefixes_by_segment[segment_index]

                if segment_index == len(segments) - 1:
                    # every newly created full-length prefix is a chain ending at
                    # this call and must be considered for the match report,
                    # even if an earlier (smaller) chain for the same first
                    # position is retained in the bucket.
                    complete_chains.append(prefix)

                existing = bucket.get(first)
                if existing is None:
                    bucket[first] = prefix
                # else the existing chain ends at an earlier position and is
                # lexicographically smaller, so it is retained instead.

            if complete_chains:
                # report exactly one match at this call: the smallest complete chain.
                best = min(complete_chains, key=lambda p: p.positions)
                # the lazy result keeps only the small position tuple and the call
                # address per segment; heavy evidence is rebuilt at render time.
                segment_addresses = tuple(address_by_position[pos] for pos in best.positions)
                result = _LazySequenceResult(sequence, best.positions, segment_addresses, evidence_cache)
                self.matches[rule.name].append((ch.address, result))

            # drop state for first positions that can never be extended again.
            # a first position f leaves the window when `position - f >= max_span`;
            # it was still eligible to end a chain at this position, so this
            # pruning happens only after matching.
            for bucket in prefixes_by_segment:
                while bucket and position - next(iter(bucket)) >= max_span:
                    bucket.popitem(last=False)

            # evict rolling-window state for positions that can no longer be part
            # of any future chain.
            while address_by_position and position - next(iter(address_by_position)) >= max_span:
                expired_position = next(iter(address_by_position))
                address_by_position.popitem(last=False)
                for j in range(len(segments)):
                    evidence_cache.pop((j, expired_position), None)


def find_thread_capabilities(
    ruleset: RuleSet, extractor: DynamicFeatureExtractor, ph: ProcessHandle, th: ThreadHandle
) -> ThreadCapabilities:
    """
    find matches for the given rules within the given thread,
    which includes matches for all the spans and calls within it.
    """
    # all features found within this thread,
    # includes features found within calls.
    features: FeatureSet = collections.defaultdict(set)

    # matches found at the call scope.
    # might be found at different calls, that's ok.
    call_matches: MatchResults = collections.defaultdict(list)

    span_matcher = SpanOfCallsMatcher(ruleset)
    sequence_matcher = SequenceMatcher(ruleset)

    call_count = 0
    for ch in extractor.get_calls(ph, th):
        # calls within a thread are numbered from zero in extractor traversal order.
        # this position is independent of the call's address (its event id).
        position = call_count
        call_count += 1
        call_capabilities = find_call_capabilities(ruleset, extractor, ph, th, ch)
        for feature, vas in call_capabilities.features.items():
            features[feature].update(vas)

        for rule_name, res in call_capabilities.matches.items():
            call_matches[rule_name].extend(res)

        span_matcher.next(ch, call_capabilities.features)
        sequence_matcher.next(position, ch, call_capabilities.features)

    for feature, va in itertools.chain(extractor.extract_thread_features(ph, th), extractor.extract_global_features()):
        features[feature].add(va)

    # sequence rules match at the ending call, but the chain evidence is indexed
    # into the thread's feature set so that thread/process/file rules can use
    # `match` references against the selected chain.
    for rule_name, res in sequence_matcher.matches.items():
        rule = ruleset[rule_name]
        for va, _ in res:
            capa.engine.index_rule_matches(features, rule, [va])

    # matches found within this thread.
    _, matches = ruleset.match(Scope.THREAD, features, th.address)

    for rule_name, res in matches.items():
        rule = ruleset[rule_name]
        for va, _ in res:
            capa.engine.index_rule_matches(features, rule, [va])

    logger.debug(
        "analyzed thread %d[%d] with %d events, %d features, and %d matches",
        th.address.process.pid,
        th.address.tid,
        call_count,
        len(features),
        len(matches) + len(span_matcher.matches) + len(sequence_matcher.matches) + len(call_matches),
    )
    return ThreadCapabilities(
        features,
        matches,
        span_matcher.matches,
        sequence_matcher.matches,
        call_matches,
    )


@dataclass
class ProcessCapabilities:
    process_matches: MatchResults
    thread_matches: MatchResults
    span_matches: MatchResults
    sequence_matches: MatchResults
    call_matches: MatchResults
    feature_count: int


def find_process_capabilities(
    ruleset: RuleSet, extractor: DynamicFeatureExtractor, ph: ProcessHandle
) -> ProcessCapabilities:
    """
    find matches for the given rules within the given process.
    """
    # all features found within this process,
    # includes features found within threads (and calls).
    process_features: FeatureSet = collections.defaultdict(set)

    # matches found at the basic threads.
    # might be found at different threads, that's ok.
    thread_matches: MatchResults = collections.defaultdict(list)

    # matches found at the span-of-calls scope.
    # might be found at different spans, that's ok.
    span_matches: MatchResults = collections.defaultdict(list)

    # matches found by sequence rules, one per chain-ending call.
    sequence_matches: MatchResults = collections.defaultdict(list)

    # matches found at the call scope.
    # might be found at different calls, that's ok.
    call_matches: MatchResults = collections.defaultdict(list)

    for th in extractor.get_threads(ph):
        thread_capabilities = find_thread_capabilities(ruleset, extractor, ph, th)
        for feature, vas in thread_capabilities.features.items():
            process_features[feature].update(vas)

        for rule_name, res in thread_capabilities.thread_matches.items():
            thread_matches[rule_name].extend(res)

        for rule_name, res in thread_capabilities.span_matches.items():
            span_matches[rule_name].extend(res)

        for rule_name, res in thread_capabilities.sequence_matches.items():
            sequence_matches[rule_name].extend(res)

        for rule_name, res in thread_capabilities.call_matches.items():
            call_matches[rule_name].extend(res)

    for feature, va in itertools.chain(extractor.extract_process_features(ph), extractor.extract_global_features()):
        process_features[feature].add(va)

    _, process_matches = ruleset.match(Scope.PROCESS, process_features, ph.address)

    logger.debug(
        "analyzed process %d and extracted %d features with %d matches",
        ph.address.pid,
        len(process_features),
        len(process_matches),
    )
    return ProcessCapabilities(
        process_matches,
        thread_matches,
        span_matches,
        sequence_matches,
        call_matches,
        len(process_features),
    )


def find_dynamic_capabilities(
    ruleset: RuleSet, extractor: DynamicFeatureExtractor, disable_progress: bool = False
) -> Capabilities:
    all_process_matches: MatchResults = collections.defaultdict(list)
    all_thread_matches: MatchResults = collections.defaultdict(list)
    all_span_matches: MatchResults = collections.defaultdict(list)
    all_sequence_matches: MatchResults = collections.defaultdict(list)
    all_call_matches: MatchResults = collections.defaultdict(list)

    # Accumulate into a list to avoid O(n²) tuple concatenation.
    # Tuples are immutable, so `t += (x,)` copies the entire tuple each time.
    process_feature_counts: list[rdoc.ProcessFeatureCount] = []

    assert isinstance(extractor, DynamicFeatureExtractor)
    processes: list[ProcessHandle] = list(extractor.get_processes())
    n_processes: int = len(processes)

    with capa.helpers.CapaProgressBar(
        console=capa.helpers.log_console, transient=True, disable=disable_progress
    ) as pbar:
        task = pbar.add_task("matching", total=n_processes, unit="processes")
        for p in processes:
            process_capabilities = find_process_capabilities(ruleset, extractor, p)
            process_feature_counts.append(
                rdoc.ProcessFeatureCount(
                    address=frz.Address.from_capa(p.address), count=process_capabilities.feature_count
                )
            )

            for rule_name, res in process_capabilities.process_matches.items():
                all_process_matches[rule_name].extend(res)
            for rule_name, res in process_capabilities.thread_matches.items():
                all_thread_matches[rule_name].extend(res)
            for rule_name, res in process_capabilities.span_matches.items():
                all_span_matches[rule_name].extend(res)
            for rule_name, res in process_capabilities.sequence_matches.items():
                all_sequence_matches[rule_name].extend(res)
            for rule_name, res in process_capabilities.call_matches.items():
                all_call_matches[rule_name].extend(res)

            pbar.advance(task)

    # collection of features that captures the rule matches within process and thread scopes.
    # mapping from feature (matched rule) to set of addresses at which it matched.
    process_and_lower_features: FeatureSet = collections.defaultdict(set)
    for rule_name, results in itertools.chain(
        all_process_matches.items(),
        all_thread_matches.items(),
        all_span_matches.items(),
        all_sequence_matches.items(),
        all_call_matches.items(),
    ):
        locations = {p[0] for p in results}
        rule = ruleset[rule_name]
        capa.engine.index_rule_matches(process_and_lower_features, rule, locations)

    all_file_capabilities = find_file_capabilities(ruleset, extractor, process_and_lower_features)

    feature_counts = rdoc.DynamicFeatureCounts(
        file=all_file_capabilities.feature_count,
        processes=tuple(process_feature_counts),
    )

    matches = dict(
        itertools.chain(
            # each rule exists in exactly one scope,
            # so there won't be any overlap among these following MatchResults,
            # and we can merge the dictionaries naively.
            all_call_matches.items(),
            all_span_matches.items(),
            all_sequence_matches.items(),
            all_thread_matches.items(),
            all_process_matches.items(),
            all_file_capabilities.matches.items(),
        )
    )

    return Capabilities(matches, feature_counts)
