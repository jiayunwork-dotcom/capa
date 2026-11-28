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
three-valued matching over *suspicious* feature occurrences.

background
----------

static analysis does not always produce ground truth: a decoded call target or
a reconstructed string may be uncertain. today capa treats every extracted
feature as a confirmed fact, so a rule either matches or does not.

this module keeps the uncertain observations around as *suspicious occurrences*
and answers a different question: for a rule (or any logic expression), does it

  - match under **every** completion of the suspicious facts (a definite hit),
  - match under **no** completion (a definite miss), or
  - match under some but not all completions (undecided)?

a completion independently keeps or drops each suspicious occurrence, while the
confirmed features are always present.

representation and solving
--------------------------

each suspicious occurrence gets a stable boolean variable, its ``id``. the
truth value of every feature leaf and every logic node is represented exactly as
a boolean function of those variables via a bit-packed truth table
(:class:`BoolExpr`). a node whose table is all-ones / all-zeros is a constant,
whatever the completion; anything else is undecided.

truth tables make the required correlations exact for free:

  - one occurrence feeding several conditions references the same variable id,
    so ``A or not A`` folds to the all-ones table (definite hit) and
    ``A and not A`` to all-zeros (definite miss); the conditions are never
    treated as independent unknowns;
  - a string that satisfies both a substring and a regex feature contributes
    the same variable to both leaves;
  - ``count``/``some`` count *distinct* occurrence ids, so listing the same
    occurrence twice never inflates a count.

a table over ``k`` variables uses ``2**k`` bits, so exact inference is bounded
by a *support budget*: when an expression would depend on more than
``max_support`` variables, :class:`BudgetExceeded` is raised and the caller
records an undecided verdict with a reason rather than guessing. expressions
that are structurally constant (tautologies, contradictions, satisfied bounds)
are folded before any table grows, which keeps repeated combinations of small
subexpressions cheap regardless of the total number of suspicious occurrences.

variables with negative ids do not correspond to occurrences: they stand in for
rules whose own verdict is undecided (for example, because of a budget cut), so
a dependent rule never silently turns an unknown dependency into a fact.
"""

from __future__ import annotations

import itertools
from enum import Enum
from typing import Union, Mapping, Iterable, Optional
from dataclasses import field, dataclass

import capa.engine
import capa.features.common
from capa.features.common import Feature
from capa.features.address import Address

#: exact three-valued inference is guaranteed up to this many suspicious variables.
DEFAULT_MAX_SUPPORT = 12


class Verdict(str, Enum):
    """the three-valued result of evaluating against suspicious evidence."""

    #: true under every possible completion.
    DEFINITE_MATCH = "definite match"
    #: false under every possible completion.
    DEFINITE_NO_MATCH = "definite no match"
    #: true under some completions and false under others, or not enough solving budget.
    UNDECIDED = "undecided"

    def __str__(self):
        return self.value


class BudgetExceeded(Exception):
    """
    raised when an expression would depend on more boolean variables than the
    configured support budget allows.

    the caller is expected to turn this into an
    :data:`Verdict.UNDECIDED` verdict carrying ``reason``.
    """

    def __init__(self, support_size: int, max_support: int):
        self.support_size = support_size
        self.max_support = max_support
        super().__init__(
            f"solving budget exceeded: expression depends on {support_size} suspicious "
            f"occurrences but the budget is {max_support}"
        )


@dataclass(frozen=True)
class SuspiciousOccurrence:
    """
    a single feature observation that is not confirmed evidence.

    the tuple (scope, feature, address) uniquely identifies an occurrence:
    registering the same tuple more than once does not create a second variable
    and therefore never inflates occurrence counts.

    args:
      id: stable boolean variable id assigned by :class:`SuspiciousEvidence`, non-negative.
      scope: the matcher scope at which the occurrence is visible.
      feature: the feature that would be present if the occurrence is kept.
      address: where the feature was (possibly) observed.
    """

    id: int
    scope: str
    feature: Feature
    address: Address


class SuspiciousEvidence:
    """
    the collection of suspicious occurrences handed to a matcher.

    occurrences are de-duplicated on construction and grouped by scope. all
    confirmed (non-suspicious) features remain outside this structure and are
    always treated as present.

    an empty instance is a valid input: matching then has exactly the classic
    two-valued behavior.
    """

    def __init__(self, occurrences: Optional[Iterable[SuspiciousOccurrence]] = None):
        # canonical ordering keeps variable ids and every derived table deterministic.
        #
        # the ids carried by the occurrences are preserved (rather than reassigned
        # from zero) so that a caller can round trip reports which use sparse or
        # shuffled ids: witnesses recorded against an id must keep pointing at the
        # same occurrence after serialization, regardless of list order.
        deduped: dict[tuple[str, Feature, Address], SuspiciousOccurrence] = {}
        ids: dict[int, tuple[str, Feature, Address]] = {}
        for occurrence in occurrences or ():
            if not isinstance(occurrence, SuspiciousOccurrence):
                raise TypeError(f"expected SuspiciousOccurrence, got {type(occurrence).__name__}")
            key = (occurrence.scope, occurrence.feature, occurrence.address)
            if key in deduped:
                # listing the same observation twice never creates a second variable.
                continue

            occurrence_id = occurrence.id
            if isinstance(occurrence_id, bool) or not isinstance(occurrence_id, int):
                raise TypeError(f"suspicious occurrence id must be an integer, got {occurrence_id!r}")
            if occurrence_id < 0:
                raise ValueError(f"suspicious occurrence id must be non-negative, got {occurrence_id}")
            if occurrence_id in ids:
                raise ValueError(
                    f"duplicate suspicious occurrence id {occurrence_id}: "
                    f"already used by {ids[occurrence_id]!r}, cannot reuse for {key!r}"
                )

            ids[occurrence_id] = key
            deduped[key] = SuspiciousOccurrence(
                id=occurrence_id, scope=occurrence.scope, feature=occurrence.feature, address=occurrence.address
            )

        self._occurrences: tuple[SuspiciousOccurrence, ...] = tuple(deduped.values())
        self._by_id: dict[int, SuspiciousOccurrence] = {occurrence.id: occurrence for occurrence in self._occurrences}

    def __len__(self) -> int:
        return len(self._occurrences)

    def __iter__(self):
        return iter(self._occurrences)

    def __bool__(self) -> bool:
        return bool(self._occurrences)

    @property
    def occurrences(self) -> tuple[SuspiciousOccurrence, ...]:
        return self._occurrences

    # static scope containment: occurrence scope -> scopes at which it is visible.
    # an occurrence at an inner scope is visible at every enclosing scope,
    # matching how confirmed features are aggregated up the scope tree.
    _STATIC_SCOPE_VISIBLE_AT = {
        "instruction": ("instruction", "basic block", "function", "file"),
        "basic block": ("basic block", "function", "file"),
        "function": ("function", "file"),
        "file": ("file",),
        # global features are visible at every scope, like confirmed global features.
        "global": ("global", "file", "function", "basic block", "instruction"),
    }
    _DYNAMIC_SCOPE_VISIBLE_AT = {
        "call": ("call", "span of calls", "thread", "process", "file"),
        "span of calls": ("span of calls", "thread", "process", "file"),
        "thread": ("thread", "process", "file"),
        "process": ("process", "file"),
    }

    def for_scope(self, scope: Union[str, object]) -> SuspiciousEvidence:
        """
        return the occurrences visible at the given scope (a ``Scope`` enum or its value).

        occurrences at inner scopes are included because matching at an enclosing
        scope sees everything extracted beneath it (e.g. a function sees the
        suspicious features of its instructions). global occurrences are visible
        everywhere, mirroring the confirmed-feature pipeline.
        """
        scope_value = str(scope.value if hasattr(scope, "value") else scope)
        return SuspiciousEvidence(
            occurrence
            for occurrence in self._occurrences
            if scope_value
            in (
                self._STATIC_SCOPE_VISIBLE_AT.get(occurrence.scope)
                or self._DYNAMIC_SCOPE_VISIBLE_AT.get(occurrence.scope)
                or (occurrence.scope,)
            )
        )

    def get(self, occurrence_id: int) -> SuspiciousOccurrence:
        return self._by_id[occurrence_id]

    @classmethod
    def from_tuples(cls, scope: str, items: Iterable[tuple[Feature, Address]]) -> SuspiciousEvidence:
        """convenience builder from (feature, address) pairs sharing one scope."""
        return cls(
            SuspiciousOccurrence(id=i, scope=scope, feature=feature, address=address)
            for i, (feature, address) in enumerate(items)
        )


class BoolExpr:
    """
    an exact boolean function of suspicious-occurrence variables.

    the function is stored as a bit-packed truth table over ``support``:
    a sorted tuple of the variable ids it depends on. for row ``r`` (bit ``i``
    of the row is the value of ``support[i]``), bit ``r`` of ``table`` is the
    function output. a constant function has an empty support and a table of
    either 0 or 1.

    tables are merged by relabeling rows into the union of the operands'
    supports, which is what makes shared variables correlate: ``A or not A``
    sees the same ``A`` on both sides and folds to a constant.
    """

    __slots__ = ("support", "table")

    def __init__(self, support: tuple[int, ...], table: int):
        self.support = support
        self.table = table

    # ------------------------------------------------------------------ basics

    @staticmethod
    def constant(value: bool) -> BoolExpr:
        return BoolExpr((), 1 if value else 0)

    @staticmethod
    def variable(variable_id: int) -> BoolExpr:
        # table over the single row where the variable is present.
        return BoolExpr((variable_id,), 0b10)

    @property
    def is_constant(self) -> bool:
        return not self.support

    @property
    def verdict(self) -> Verdict:
        if not self.support:
            return Verdict.DEFINITE_MATCH if self.table == 1 else Verdict.DEFINITE_NO_MATCH
        if self.table == (1 << (1 << len(self.support))) - 1:
            return Verdict.DEFINITE_MATCH
        if self.table == 0:
            return Verdict.DEFINITE_NO_MATCH
        return Verdict.UNDECIDED

    def __eq__(self, other) -> bool:
        return isinstance(other, BoolExpr) and self.support == other.support and self.table == other.table

    def __hash__(self) -> int:
        return hash((self.support, self.table))

    def __repr__(self) -> str:
        if not self.support:
            return f"BoolExpr(const={self.table})"
        return f"BoolExpr(support={self.support}, table=0x{self.table:x})"

    # --------------------------------------------------------------- operations

    @staticmethod
    def _merge_supports(left: BoolExpr, right: BoolExpr) -> tuple[int, ...]:
        return tuple(sorted(set(left.support) | set(right.support)))

    @staticmethod
    def _rebase(expr: BoolExpr, support: tuple[int, ...], max_support: int) -> int:
        """return expr's table relabeled onto the given (super)set of variables."""
        if expr.support == support:
            return expr.table

        support_size = len(support)
        if support_size > max_support:
            raise BudgetExceeded(support_size, max_support)

        index = {variable_id: i for i, variable_id in enumerate(support)}
        table = 0
        # map each row of expr onto every row of the merged support that agrees on it.
        for row in range(1 << len(expr.support)):
            if not (expr.table >> row) & 1:
                continue
            fixed = 0
            for i, variable_id in enumerate(expr.support):
                if (row >> i) & 1:
                    fixed |= 1 << index[variable_id]
            free_positions = [i for i, variable_id in enumerate(support) if variable_id not in expr.support]
            for assignment in range(1 << len(free_positions)):
                merged_row = fixed
                for j, position in enumerate(free_positions):
                    if (assignment >> j) & 1:
                        merged_row |= 1 << position
                table |= 1 << merged_row
        return table

    def _binop(self, other: BoolExpr, op, max_support: int) -> BoolExpr:
        if self.support == other.support:
            support = self.support
            left_table = self.table
            right_table = other.table
        else:
            support = self._merge_supports(self, other)
            left_table = self._rebase(self, support, max_support)
            right_table = self._rebase(other, support, max_support)

        if not support:
            return BoolExpr.constant(bool(op(self.table, other.table)))

        row_count = 1 << len(support)
        full = (1 << row_count) - 1
        if op is any:  # OR
            table = left_table | right_table
        elif op is all:  # AND
            table = left_table & right_table
        else:
            table = 0
            for row in range(row_count):
                if op((left_table >> row) & 1, (right_table >> row) & 1):
                    table |= 1 << row

        if table == 0:
            return BoolExpr.constant(False)
        if table == full:
            return BoolExpr.constant(True)
        # drop variables that no longer influence the result.
        return BoolExpr._minimize(support, table, max_support)

    def __or__(self, other: BoolExpr):  # pragma: no cover - explicit budget lives below
        raise NotImplementedError("use bitor/bitand with an explicit budget")

    def bitor(self, other: BoolExpr, max_support: int) -> BoolExpr:
        # only empty-support tables are constants; a non-empty table may hold any bit pattern
        # (e.g. "not A" is table 0x1 over one variable and must not be read as TRUE).
        if self.is_constant:
            return other if self.table == 0 else BoolExpr.constant(True)
        if other.is_constant:
            return self if other.table == 0 else BoolExpr.constant(True)
        return self._binop(other, any, max_support)

    def bitand(self, other: BoolExpr, max_support: int) -> BoolExpr:
        if self.is_constant:
            return other if self.table == 1 else BoolExpr.constant(False)
        if other.is_constant:
            return self if other.table == 1 else BoolExpr.constant(False)
        return self._binop(other, all, max_support)

    def bitnot(self, max_support: int) -> BoolExpr:
        if not self.support:
            return BoolExpr.constant(self.table == 0)
        full = (1 << (1 << len(self.support))) - 1
        return BoolExpr._minimize(self.support, full ^ self.table, max_support)

    @staticmethod
    def _minimize(support: tuple[int, ...], table: int, max_support: int) -> BoolExpr:
        """drop variables that do not influence the table (constant after folding)."""
        if len(support) > max_support:
            raise BudgetExceeded(len(support), max_support)

        kept: list[int] = []
        for i, _variable_id in enumerate(support):
            bit = 1 << i
            # pair up rows differing only in this variable; an irrelevant variable agrees in each pair.
            relevant = False
            for row in range(1 << len(support)):
                if (row >> i) & 1:
                    continue
                paired = row | bit
                if ((table >> row) & 1) != ((table >> paired) & 1):
                    relevant = True
                    break
            if relevant:
                kept.append(i)

        if not kept:
            # all variables irrelevant: table must be constant.
            return BoolExpr.constant(bool(table & 1))
        if len(kept) == len(support):
            return BoolExpr(support, table)

        new_support = tuple(support[i] for i in kept)
        new_table = 0
        for new_row in range(1 << len(kept)):
            old_row = 0
            for j, i in enumerate(kept):
                if (new_row >> j) & 1:
                    old_row |= 1 << i
            if (table >> old_row) & 1:
                new_table |= 1 << new_row
        return BoolExpr(new_support, new_table)

    @staticmethod
    def at_least(terms: list[BoolExpr], count: int, max_support: int) -> BoolExpr:
        """exact cardinality constraint: at least ``count`` of the terms are true."""
        if count <= 0:
            return BoolExpr.constant(True)

        constants_true = sum(1 for term in terms if term.is_constant and term.table == 1)
        if constants_true >= count:
            return BoolExpr.constant(True)

        variables = [term for term in terms if not term.is_constant or term.table != 1]
        # constant-false terms never contribute.
        variables = [term for term in variables if not (term.is_constant and term.table == 0)]
        count -= constants_true
        if count > len(variables):
            return BoolExpr.constant(False)
        if not variables:
            return BoolExpr.constant(count <= 0)

        support = tuple(sorted(set(itertools.chain.from_iterable(term.support for term in variables))))
        if len(support) > max_support:
            raise BudgetExceeded(len(support), max_support)

        rebased = [BoolExpr._rebase(term, support, max_support) for term in variables]
        row_count = 1 << len(support)
        full = (1 << row_count) - 1
        table = 0
        for row in range(row_count):
            satisfied = 0
            for term_table in rebased:
                if (term_table >> row) & 1:
                    satisfied += 1
                    if satisfied >= count:
                        break
            if satisfied >= count:
                table |= 1 << row

        if table == 0:
            return BoolExpr.constant(False)
        if table == full:
            return BoolExpr.constant(True)
        return BoolExpr._minimize(support, table, max_support)

    @staticmethod
    def count_bounds(
        variable_ids: tuple[int, ...],
        known_count: int,
        minimum: int,
        maximum: int,
        max_support: int,
    ) -> BoolExpr:
        """
        predicate ``minimum <= known_count + k <= maximum`` where ``k`` is the
        number of present variables from ``variable_ids`` (each counted once).
        """
        if known_count > maximum:
            return BoolExpr.constant(False)
        if known_count + len(variable_ids) < minimum:
            return BoolExpr.constant(False)
        if minimum <= known_count and known_count + len(variable_ids) <= maximum:
            return BoolExpr.constant(True)
        if not variable_ids:
            return BoolExpr.constant(minimum <= known_count <= maximum)

        support = tuple(sorted(variable_ids))
        if len(support) > max_support:
            raise BudgetExceeded(len(support), max_support)

        row_count = 1 << len(support)
        full = (1 << row_count) - 1
        table = 0
        for row in range(row_count):
            total = known_count + row.bit_count()
            if minimum <= total <= maximum:
                table |= 1 << row

        if table == 0:
            return BoolExpr.constant(False)
        if table == full:
            return BoolExpr.constant(True)
        return BoolExpr._minimize(support, table, max_support)

    # --------------------------------------------------------------- witnesses

    def witness(self, value: bool) -> Optional[dict[int, bool]]:
        """
        return one assignment to the support variables under which the function
        evaluates to ``value``, or ``None`` if no such assignment exists.
        """
        if not self.support:
            return {} if bool(self.table) == value else None

        for row in range(1 << len(self.support)):
            if bool((self.table >> row) & 1) == value:
                return {variable_id: bool((row >> i) & 1) for i, variable_id in enumerate(self.support)}
        return None


@dataclass
class RuleVerdict:
    """the three-valued verdict for one rule at one scope location."""

    verdict: Verdict
    reason: Optional[str] = None
    #: a completion (occurrence id -> present?) proving a definite/undecided result, when available.
    witness_present: frozenset[int] = frozenset()
    witness_absent: frozenset[int] = frozenset()


@dataclass
class UncertainOutcome:
    """
    the result of a three-valued match over one feature set.

    args:
      verdicts: rule name -> verdict for every rule that was a candidate.
      rule_exprs: rule name -> exact boolean expression (external variables may appear
        when a dependency itself was undecided).
      external_reasons: negative variable id -> human-readable reason.
      evidence: the suspicious evidence used for this match.
    """

    verdicts: dict[str, RuleVerdict] = field(default_factory=dict)
    rule_exprs: dict[str, BoolExpr] = field(default_factory=dict)
    external_reasons: dict[int, str] = field(default_factory=dict)
    evidence: Optional[SuspiciousEvidence] = None


def _feature_matches_known(feature: Feature, features: capa.engine.FeatureSet) -> bool:
    """boolean (two-valued) match of a rule feature against confirmed features."""
    # non-hashable and specialized features keep their own evaluate() semantics;
    # we only need the boolean outcome, not locations.
    if isinstance(feature, (capa.features.common.Substring, capa.features.common.Regex)):
        for candidate in features:
            if isinstance(candidate, capa.features.common.String) and feature.evaluate({
                candidate: features[candidate]
            }):
                return True
        return False
    if isinstance(feature, capa.features.common.Bytes):
        for candidate in features:
            if isinstance(candidate, capa.features.common.Bytes) and candidate.value.startswith(feature.value):
                return True
        return False
    if isinstance(feature, capa.features.common.OS):
        for candidate in features:
            if isinstance(candidate, capa.features.common.OS):
                if capa.features.common.OS_ANY in (feature.value, candidate.value) or feature.value == candidate.value:
                    return True
        return False
    return feature in features


def _count_feature_known(feature: Feature, features: capa.engine.FeatureSet) -> int:
    """number of confirmed locations of a feature, mirroring Range/count semantics."""
    if isinstance(feature, (capa.features.common.Substring, capa.features.common.Regex)):
        locations: set[Address] = set()
        for candidate, candidate_locations in features.items():
            if isinstance(candidate, capa.features.common.String) and feature.evaluate({
                candidate: candidate_locations
            }):
                locations.update(candidate_locations)
        return len(locations)
    if isinstance(feature, capa.features.common.Bytes):
        locations = set()
        for candidate, candidate_locations in features.items():
            if isinstance(candidate, capa.features.common.Bytes) and candidate.value.startswith(feature.value):
                locations.update(candidate_locations)
        return len(locations)
    if isinstance(feature, capa.features.common.OS):
        locations = set()
        for candidate, candidate_locations in features.items():
            if isinstance(candidate, capa.features.common.OS) and (
                capa.features.common.OS_ANY in (feature.value, candidate.value) or feature.value == candidate.value
            ):
                locations.update(candidate_locations)
        return len(locations)
    return len(features.get(feature, ()))


def _suspicious_matches(
    feature: Feature, occurrences: tuple[SuspiciousOccurrence, ...]
) -> tuple[SuspiciousOccurrence, ...]:
    """occurrences whose (possible) feature satisfies the given rule feature."""
    matches: list[SuspiciousOccurrence] = []
    for occurrence in occurrences:
        candidate = occurrence.feature

        if isinstance(feature, capa.features.common.Regex):
            if (
                isinstance(candidate, capa.features.common.String)
                and isinstance(candidate.value, str)
                and feature.re.search(candidate.value)
            ):
                matches.append(occurrence)
        elif isinstance(feature, capa.features.common.Substring):
            if (
                isinstance(candidate, capa.features.common.String)
                and isinstance(candidate.value, str)
                and isinstance(feature.value, str)
                and feature.value in candidate.value
            ):
                matches.append(occurrence)
        elif isinstance(feature, capa.features.common.Bytes):
            if isinstance(candidate, capa.features.common.Bytes) and candidate.value.startswith(feature.value):
                matches.append(occurrence)
        elif isinstance(feature, capa.features.common.OS):
            if isinstance(candidate, capa.features.common.OS) and (
                capa.features.common.OS_ANY in (feature.value, candidate.value) or feature.value == candidate.value
            ):
                matches.append(occurrence)
        elif candidate == feature:
            matches.append(occurrence)
    return tuple(matches)


class SymbolicEvaluator:
    """
    evaluates a rule tree into a :class:`BoolExpr` over suspicious variables.

    confirmed features fold into constants immediately; suspicious occurrences
    become variables. memoization is keyed by node identity so that a condition
    shared between rules is solved once and its expression reused, which keeps
    both repeated work and peak memory bounded.
    """

    def __init__(
        self,
        features: capa.engine.FeatureSet,
        evidence: SuspiciousEvidence,
        max_support: int,
        rule_exprs: Optional[dict[str, BoolExpr]] = None,
        external_reasons: Optional[dict[int, str]] = None,
        namespaces: Optional[Mapping[str, list]] = None,
        rule_names: Optional[frozenset[str]] = None,
    ):
        self.features = features
        self.evidence = evidence
        self.max_support = max_support
        self.rule_exprs = rule_exprs if rule_exprs is not None else {}
        self.external_reasons = external_reasons if external_reasons is not None else {}
        self.namespaces = namespaces if namespaces is not None else {}
        self.rule_names = rule_names if rule_names is not None else frozenset()
        self._memo: dict[int, BoolExpr] = {}
        self._next_external_id = -1

    def _external_variable(self, reason: str) -> BoolExpr:
        variable_id = self._next_external_id
        self._next_external_id -= 1
        self.external_reasons[variable_id] = reason
        return BoolExpr.variable(variable_id)

    # ------------------------------------------------------------- feature leaves

    def evaluate_feature(self, feature: Feature) -> BoolExpr:
        cached = self._memo.get(id(feature))
        if cached is not None:
            return cached

        if _feature_matches_known(feature, self.features):
            expr = BoolExpr.constant(True)
        else:
            occurrences = _suspicious_matches(feature, self.evidence.occurrences)
            if not occurrences:
                expr = BoolExpr.constant(False)
            else:
                expr = BoolExpr.constant(False)
                for occurrence in occurrences:
                    expr = expr.bitor(BoolExpr.variable(occurrence.id), self.max_support)

        self._memo[id(feature)] = expr
        return expr

    def evaluate_range(self, node: capa.engine.Range) -> BoolExpr:
        cached = self._memo.get(id(node))
        if cached is not None:
            return cached

        child = node.child
        if isinstance(child, capa.engine.Statement):
            # the rule grammar only puts features inside count/range; guard anyway.
            raise ValueError("three-valued range evaluation requires a feature child")

        known_count = _count_feature_known(child, self.features)
        suspicious = _suspicious_matches(child, self.evidence.occurrences)
        # distinct occurrence ids -> duplicate listings cannot inflate the count.
        variable_ids = tuple(sorted({occurrence.id for occurrence in suspicious}))
        expr = BoolExpr.count_bounds(variable_ids, known_count, node.min, node.max, self.max_support)
        self._memo[id(node)] = expr
        return expr

    # ----------------------------------------------------------- statement nodes

    def evaluate(self, node: Union[capa.engine.Statement, Feature]) -> BoolExpr:
        if isinstance(node, capa.engine.Range):
            return self.evaluate_range(node)
        if isinstance(node, capa.features.common.Feature):
            if isinstance(node, capa.features.common.MatchedRule):
                return self.evaluate_match(node)
            return self.evaluate_feature(node)

        cached = self._memo.get(id(node))
        if cached is not None:
            return cached

        if isinstance(node, capa.engine.And):
            expr = BoolExpr.constant(True)
            for child in node.children:
                expr = expr.bitand(self.evaluate(child), self.max_support)
        elif isinstance(node, capa.engine.Or):
            expr = BoolExpr.constant(False)
            for child in node.children:
                expr = expr.bitor(self.evaluate(child), self.max_support)
        elif isinstance(node, capa.engine.Not):
            expr = self.evaluate(node.child).bitnot(self.max_support)
        elif isinstance(node, capa.engine.Some):
            terms = [self.evaluate(child) for child in node.children]
            expr = BoolExpr.at_least(terms, node.count, self.max_support)
        elif isinstance(node, capa.engine.Subscope):
            raise ValueError("subscope statements are compiled into match rules before matching")
        else:
            raise ValueError(f"unsupported statement: {node}")

        self._memo[id(node)] = expr
        return expr

    def evaluate_match(self, node: capa.features.common.MatchedRule) -> BoolExpr:
        cached = self._memo.get(id(node))
        if cached is not None:
            return cached

        name = node.value
        assert isinstance(name, str)

        if name in self.rule_exprs:
            # direct rule dependency: reuse the exact expression so both sides
            # of the dependency see the same completion.
            expr = self.rule_exprs[name]
        elif name in self.namespaces:
            # namespace dependency: matches iff any rule in the namespace matches,
            # all evaluated against the same completion.
            expr = BoolExpr.constant(False)
            for ns_rule in self.namespaces[name]:
                ns_expr = self.rule_exprs.get(ns_rule.name)
                if ns_expr is None:
                    ns_expr = self._external_variable(f"namespace dependency {ns_rule.name!r} has no definite verdict")
                expr = expr.bitor(ns_expr, self.max_support)
        elif name in self.rule_names:
            # known rule but not evaluated yet (topological ordering should prevent this).
            expr = self._external_variable(f"dependency {name!r} evaluated out of order")
        else:
            # an unknown/unevaluated dependency stays unknown, never guessed true or false.
            expr = self._external_variable(f"unknown match reference {name!r}")

        self._memo[id(node)] = expr
        return expr


def verdict_from_expr(
    expr: BoolExpr,
    external_reasons: dict[int, str],
    evidence: SuspiciousEvidence,
) -> RuleVerdict:
    """turn a boolean expression into a :class:`RuleVerdict` with a witness completion."""
    verdict = expr.verdict

    if verdict is Verdict.UNDECIDED and any(variable_id < 0 for variable_id in expr.support):
        reason = "; ".join(sorted(external_reasons[variable_id] for variable_id in expr.support if variable_id < 0))
    elif verdict is Verdict.UNDECIDED:
        reason = f"depends on {len(expr.support)} suspicious occurrence(s): matches under some completions but not all"
    else:
        reason = None

    witness = expr.witness(verdict is not Verdict.DEFINITE_NO_MATCH)
    if witness is None:
        # definite no match: show an arbitrary (failing) completion for documentation purposes.
        witness = expr.witness(False) or {}

    present = frozenset(variable_id for variable_id, value in witness.items() if value and variable_id >= 0)
    absent = frozenset(variable_id for variable_id, value in witness.items() if not value and variable_id >= 0)
    return RuleVerdict(verdict=verdict, reason=reason, witness_present=present, witness_absent=absent)


def materialize_completion(
    features: capa.engine.FeatureSet,
    evidence: SuspiciousEvidence,
    present: frozenset[int],
) -> capa.engine.FeatureSet:
    """
    build the concrete feature set of one completion:
    all confirmed features plus the suspicious occurrences whose ids are in ``present``.
    """
    import collections

    completed = collections.defaultdict(set)
    for feature, locations in features.items():
        completed[feature].update(locations)
    for occurrence in evidence.occurrences:
        if occurrence.id in present:
            completed[occurrence.feature].add(occurrence.address)
    return completed
