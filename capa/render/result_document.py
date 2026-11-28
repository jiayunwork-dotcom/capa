# Copyright 2021 Google LLC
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

import datetime
import collections
from enum import Enum
from typing import TYPE_CHECKING, Union, Literal, Optional, TypeAlias
from pathlib import Path

from pydantic import Field, BaseModel, ConfigDict, model_validator

import capa.rules
import capa.engine
import capa.uncertainty
import capa.features.common
import capa.features.freeze as frz
import capa.features.address
import capa.features.freeze.features as frzf
from capa.rules import RuleSet
from capa.engine import MatchResults
from capa.helpers import assert_never, load_json_from_path
from capa.features.address import DynamicCallAddress

if TYPE_CHECKING:
    from capa.capabilities.common import Capabilities


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Sample(Model):
    md5: str
    sha1: str
    sha256: str
    path: str


class BasicBlockLayout(Model):
    address: frz.Address


class FunctionLayout(Model):
    address: frz.Address
    matched_basic_blocks: tuple[BasicBlockLayout, ...]


class CallLayout(Model):
    address: frz.Address
    name: str


class ThreadLayout(Model):
    address: frz.Address
    matched_calls: tuple[CallLayout, ...]


class ProcessLayout(Model):
    address: frz.Address
    name: str
    matched_threads: tuple[ThreadLayout, ...]


class StaticLayout(Model):
    functions: tuple[FunctionLayout, ...]


class DynamicLayout(Model):
    processes: tuple[ProcessLayout, ...]


Layout: TypeAlias = Union[StaticLayout, DynamicLayout]


class LibraryFunction(Model):
    address: frz.Address
    name: str


class FunctionFeatureCount(Model):
    address: frz.Address
    count: int


class ProcessFeatureCount(Model):
    address: frz.Address
    count: int


class StaticFeatureCounts(Model):
    file: int
    functions: tuple[FunctionFeatureCount, ...]


class DynamicFeatureCounts(Model):
    file: int
    processes: tuple[ProcessFeatureCount, ...]


FeatureCounts: TypeAlias = Union[StaticFeatureCounts, DynamicFeatureCounts]


class StaticAnalysis(Model):
    format: str
    arch: str
    os: str
    extractor: str
    rules: tuple[str, ...]
    base_address: frz.Address
    layout: StaticLayout
    feature_counts: StaticFeatureCounts
    library_functions: tuple[LibraryFunction, ...]


class DynamicAnalysis(Model):
    format: str
    arch: str
    os: str
    extractor: str
    rules: tuple[str, ...]
    layout: DynamicLayout
    feature_counts: DynamicFeatureCounts


Analysis: TypeAlias = Union[StaticAnalysis, DynamicAnalysis]


class Flavor(str, Enum):
    STATIC = "static"
    DYNAMIC = "dynamic"


class Metadata(Model):
    timestamp: datetime.datetime
    version: str
    # may be omitted by `exclude_none=True` (e.g. when capa runs without argv),
    # so a serialized document must still validate when the field is absent.
    argv: Optional[tuple[str, ...]] = None
    sample: Sample
    flavor: Flavor
    analysis: Analysis


class StaticMetadata(Metadata):
    flavor: Flavor = Flavor.STATIC
    analysis: StaticAnalysis  # type: ignore  # narrows Analysis union to StaticAnalysis in Pydantic subclass


class DynamicMetadata(Metadata):
    flavor: Flavor = Flavor.DYNAMIC
    analysis: DynamicAnalysis  # type: ignore  # narrows Analysis union to DynamicAnalysis in Pydantic subclass


class CompoundStatementType:
    AND = "and"
    OR = "or"
    NOT = "not"
    OPTIONAL = "optional"


class StatementModel(FrozenModel): ...


class CompoundStatement(StatementModel):
    type: str
    description: Optional[str] = None


class SomeStatement(StatementModel):
    type: Literal["some"] = "some"
    description: Optional[str] = None
    count: int


class RangeStatement(StatementModel):
    type: Literal["range"] = "range"
    description: Optional[str] = None
    min: int
    max: int
    child: frz.Feature


class SubscopeStatement(StatementModel):
    type: Literal["subscope"] = "subscope"
    description: Optional[str] = None
    scope: capa.rules.Scope


Statement = Union[
    # Note! order matters, see #1161
    RangeStatement,
    SomeStatement,
    SubscopeStatement,
    CompoundStatement,
]


class StatementNode(FrozenModel):
    type: Literal["statement"] = "statement"
    statement: Statement


def statement_from_capa(node: capa.engine.Statement) -> Statement:
    if isinstance(node, (capa.engine.And, capa.engine.Or, capa.engine.Not)):
        return CompoundStatement(type=node.__class__.__name__.lower(), description=node.description)

    elif isinstance(node, capa.engine.Some):
        if node.count == 0:
            return CompoundStatement(type=CompoundStatementType.OPTIONAL, description=node.description)

        else:
            return SomeStatement(
                description=node.description,
                count=node.count,
            )

    elif isinstance(node, capa.engine.Range):
        return RangeStatement(
            description=node.description,
            min=node.min,
            max=node.max,
            child=frzf.feature_from_capa(node.child),
        )

    elif isinstance(node, capa.engine.Subscope):
        return SubscopeStatement(
            description=node.description,
            scope=capa.rules.Scope(node.scope),
        )

    else:
        raise NotImplementedError(f"statement_from_capa({type(node)}) not implemented")


class FeatureNode(FrozenModel):
    type: Literal["feature"] = "feature"
    feature: frz.Feature


Node = Union[StatementNode, FeatureNode]


def node_from_capa(node: Union[capa.engine.Statement, capa.engine.Feature]) -> Node:
    if isinstance(node, capa.engine.Statement):
        return StatementNode(statement=statement_from_capa(node))

    elif isinstance(node, capa.engine.Feature):
        return FeatureNode(feature=frzf.feature_from_capa(node))

    else:
        assert_never(node)


def node_to_capa(
    node: Node, children: list[Union[capa.engine.Statement, capa.engine.Feature]]
) -> Union[capa.engine.Statement, capa.engine.Feature]:
    if isinstance(node, StatementNode):
        if isinstance(node.statement, CompoundStatement):
            if node.statement.type == CompoundStatementType.AND:
                return capa.engine.And(description=node.statement.description, children=children)

            elif node.statement.type == CompoundStatementType.OR:
                return capa.engine.Or(description=node.statement.description, children=children)

            elif node.statement.type == CompoundStatementType.NOT:
                return capa.engine.Not(description=node.statement.description, child=children[0])

            elif node.statement.type == CompoundStatementType.OPTIONAL:
                return capa.engine.Some(description=node.statement.description, count=0, children=children)

            else:
                assert_never(node.statement.type)

        elif isinstance(node.statement, SomeStatement):
            return capa.engine.Some(
                description=node.statement.description, count=node.statement.count, children=children
            )

        elif isinstance(node.statement, RangeStatement):
            return capa.engine.Range(
                description=node.statement.description,
                min=node.statement.min,
                max=node.statement.max,
                child=node.statement.child.to_capa(),
            )

        elif isinstance(node.statement, SubscopeStatement):
            return capa.engine.Subscope(
                description=node.statement.description, scope=node.statement.scope, child=children[0]
            )

        else:
            assert_never(node.statement)

    elif isinstance(node, FeatureNode):
        return node.feature.to_capa()

    else:
        assert_never(node)


class Match(FrozenModel):
    """
    args:
      success: did the node match?
      node: the logic node or feature node.
      children: any children of the logic node. not relevant for features, can be empty.
      locations: where the feature matched. not relevant for logic nodes (except range), can be empty.
      captures: captured values from the string/regex feature, and the locations of those values.
    """

    success: bool
    node: Node
    children: tuple["Match", ...]
    locations: tuple[frz.Address, ...]
    captures: dict[str, tuple[frz.Address, ...]]

    @classmethod
    def from_capa(
        cls,
        rules: RuleSet,
        capabilities: MatchResults,
        result: capa.engine.Result,
    ) -> "Match":
        success = bool(result)

        node = node_from_capa(result.statement)
        children = [Match.from_capa(rules, capabilities, child) for child in result.children]

        # logic expression, like `and`, don't have locations - their children do.
        # so only add `locations` to feature nodes.
        locations = []
        if isinstance(node, FeatureNode) and success:
            locations = list(map(frz.Address.from_capa, result.locations))
        elif isinstance(node, StatementNode) and isinstance(node.statement, RangeStatement) and success:
            locations = list(map(frz.Address.from_capa, result.locations))

        captures = {}
        if isinstance(result.statement, (capa.features.common._MatchedSubstring, capa.features.common._MatchedRegex)):
            captures = {
                capture: list(map(frz.Address.from_capa, locs)) for capture, locs in result.statement.matches.items()
            }

        # if we have a `match` statement, then we're referencing another rule or namespace.
        # this could an external rule (written by a human), or
        #  rule generated to support a subscope (basic block, etc.)
        # we still want to include the matching logic in this tree.
        #
        # so, we need to lookup the other rule results
        # and then filter those down to the address used here.
        # finally, splice that logic into this tree.
        if (
            isinstance(node, FeatureNode)
            and isinstance(node.feature, frzf.MatchFeature)
            # only add subtree on success,
            # because there won't be results for the other rule on failure.
            and success
        ):
            name = node.feature.match

            if name in rules:
                # this is a rule that we're matching
                #
                # pull matches from the referenced rule into our tree here.
                rule_name = name
                rule = rules[rule_name]
                rule_matches = dict(capabilities[rule_name])

                if rule.is_subscope_rule():
                    # for a subscope rule, fixup the node to be a scope node, rather than a match feature node.
                    #
                    # e.g. `contain loop/30c4c78e29bf4d54894fc74f664c62e8` -> `basic block`
                    #
                    # note! replace `node`
                    # subscopes cannot have both a static and dynamic scope set
                    assert None in (rule.scopes.static, rule.scopes.dynamic)
                    scope = rule.scopes.static or rule.scopes.dynamic
                    assert scope is not None
                    node = StatementNode(
                        statement=SubscopeStatement(
                            scope=scope,
                        )
                    )

                for location in result.locations:
                    # keep this in sync with the copy below
                    if isinstance(location, DynamicCallAddress):
                        if location in rule_matches:
                            # exact match, such as matching a call-scoped rule.
                            children.append(Match.from_capa(rules, capabilities, rule_matches[location]))
                        # we'd like to assert the scope of the current rule is span-of-calls
                        # but we don't have that data here.
                        else:
                            # Span-of-calls scopes can match each other, but they don't strictly contain each other,
                            #  like the way a function contains a basic block.
                            # So when we have a match within a span for another span, we need to look
                            #  for all the places it might be found.
                            #
                            # Despite the edge cases (like API hammering), this turns out to be pretty easy:
                            #  collect the most recent match (with the given name) prior to the wanted location.
                            matches_in_thread = sorted([
                                (a.id, m)
                                for a, m in rule_matches.items()
                                if isinstance(a, DynamicCallAddress)
                                and a.thread == location.thread
                                and a.id <= location.id
                            ])
                            if matches_in_thread:
                                _, most_recent_match = matches_in_thread[-1]
                                children.append(Match.from_capa(rules, capabilities, most_recent_match))

                    else:
                        children.append(Match.from_capa(rules, capabilities, rule_matches[location]))
            else:
                # this is a namespace that we're matching
                #
                # check for all rules in the namespace,
                # seeing if they matched.
                # if so, pull their matches into our match tree here.
                ns_name = name
                ns_rules = rules.rules_by_namespace[ns_name]

                for rule in ns_rules:
                    if rule.name in capabilities:
                        # the rule matched, so splice results into our tree here.
                        #
                        # note, there's a shortcoming in our result document schema here:
                        # we lose the name of the rule that matched in a namespace.
                        # for example, if we have a statement: `match: runtime/dotnet`
                        # and we get matches, we can say the following:
                        #
                        #     match: runtime/dotnet @ 0x0
                        #       or:
                        #         import: mscoree._CorExeMain @ 0x402000
                        #
                        # however, we lose the fact that it was rule
                        #   "compiled to the .NET platform"
                        # that contained this logic and did the match.
                        #
                        # we could introduce an intermediate node here.
                        # this would be a breaking change and require updates to the renderers.
                        # in the meantime, the above might be sufficient.
                        rule_matches = dict(capabilities[rule.name])
                        for location in result.locations:
                            # doc[locations] contains all matches for the given namespace.
                            # for example, the feature might be `match: anti-analysis/packer`
                            # which matches against "generic unpacker" and "UPX".
                            # in this case, doc[locations] contains locations for *both* of those.
                            #
                            # rule_matches contains the matches for the specific rule.
                            # this is a subset of doc[locations].
                            #
                            # so, grab only the locations for current rule.

                            # keep this in sync with the block above.
                            if isinstance(location, DynamicCallAddress):
                                if location in rule_matches:
                                    children.append(Match.from_capa(rules, capabilities, rule_matches[location]))
                                else:
                                    matches_in_thread = sorted([
                                        (a.id, m)
                                        for a, m in rule_matches.items()
                                        if isinstance(a, DynamicCallAddress)
                                        and a.thread == location.thread
                                        and a.id <= location.id
                                    ])
                                    # namespace matches may not occur within the same thread as the result, so only
                                    # proceed if a match within the same thread is found
                                    if matches_in_thread:
                                        _, most_recent_match = matches_in_thread[-1]
                                        children.append(Match.from_capa(rules, capabilities, most_recent_match))
                            else:
                                if location in rule_matches:
                                    children.append(Match.from_capa(rules, capabilities, rule_matches[location]))

        return cls(
            success=success,
            node=node,
            children=tuple(children),
            locations=tuple(locations),
            captures={capture: tuple(captures[capture]) for capture in captures},
        )

    def to_capa(self, rules_by_name: dict[str, capa.rules.Rule]) -> capa.engine.Result:
        children = [child.to_capa(rules_by_name) for child in self.children]
        statement = node_to_capa(self.node, [child.statement for child in children])

        if isinstance(self.node, FeatureNode):
            feature = self.node.feature

            if isinstance(feature, (frzf.SubstringFeature, frzf.RegexFeature)):
                matches = {capture: {loc.to_capa() for loc in locs} for capture, locs in self.captures.items()}

                if isinstance(feature, frzf.SubstringFeature):
                    assert isinstance(statement, capa.features.common.Substring)
                    statement = capa.features.common._MatchedSubstring(statement, matches)
                elif isinstance(feature, frzf.RegexFeature):
                    assert isinstance(statement, capa.features.common.Regex)
                    statement = capa.features.common._MatchedRegex(statement, matches)
                else:
                    assert_never(feature)

        # apparently we don't have to fixup match and subscope entries here.
        # at least, default, verbose, and vverbose renderers seem to work well without any special handling here.
        #
        # children contains a single tree of results, corresponding to the logic of the matched rule.
        # self.node.feature.match contains the name of the rule that was matched.
        # so its all available to reconstruct, if necessary.

        return capa.features.common.Result(
            success=self.success,
            statement=statement,
            locations={loc.to_capa() for loc in self.locations},
            children=children,
        )

    def __str__(self):
        # as this object isn't user facing, this formatting is just to help with debugging

        lines = []

        def rec(m: "Match", indent: int):
            if isinstance(m.node, StatementNode):
                line = ("  " * indent) + str(m.node.statement.type) + " " + str(m.success)
            elif isinstance(m.node, FeatureNode):
                line = ("  " * indent) + str(m.node.feature) + " " + str(m.success) + " " + str(m.locations)
            else:
                raise ValueError("unexpected node type")

            lines.append(line)

            for child in m.children:
                rec(child, indent + 1)

        rec(self, 0)
        return "\n".join(lines)


def parse_parts_id(s: str):
    id_ = ""
    parts = s.split("::")
    if len(parts) > 0:
        last = parts.pop()
        last, _, id_ = last.rpartition(" ")
        id_ = id_.lstrip("[").rstrip("]")
        parts.append(last)
    return tuple(parts), id_


class AttackSpec(FrozenModel):
    """
    given an ATT&CK spec like: `Tactic::Technique::Subtechnique [Identifier]`
    e.g., `Execution::Command and Scripting Interpreter::Python [T1059.006]`

    args:
      tactic: like `Tactic` above, perhaps "Execution"
      technique: like `Technique` above, perhaps "Command and Scripting Interpreter"
      subtechnique: like `Subtechnique` above, perhaps "Python"
      id: like `Identifier` above, perhaps "T1059.006"
    """

    parts: tuple[str, ...]
    tactic: str
    technique: str
    subtechnique: str
    id: str

    @classmethod
    def from_str(cls, s) -> "AttackSpec":
        tactic = ""
        technique = ""
        subtechnique = ""
        parts, id_ = parse_parts_id(s)
        if len(parts) > 0:
            tactic = parts[0]
        if len(parts) > 1:
            technique = parts[1]
        if len(parts) > 2:
            subtechnique = parts[2]

        return cls(
            parts=parts,
            tactic=tactic,
            technique=technique,
            subtechnique=subtechnique,
            id=id_,
        )


class MBCSpec(FrozenModel):
    """
    given an MBC spec like: `Objective::Behavior::Method [Identifier]`
    e.g., `Collection::Input Capture::Mouse Events [E1056.m01]`

    args:
      objective: like `Objective` above, perhaps "Collection"
      behavior: like `Behavior` above, perhaps "Input Capture"
      method: like `Method` above, perhaps "Mouse Events"
      id: like `Identifier` above, perhaps "E1056.m01"
    """

    parts: tuple[str, ...]
    objective: str
    behavior: str
    method: str
    id: str

    @classmethod
    def from_str(cls, s) -> "MBCSpec":
        objective = ""
        behavior = ""
        method = ""
        parts, id_ = parse_parts_id(s)
        if len(parts) > 0:
            objective = parts[0]
        if len(parts) > 1:
            behavior = parts[1]
        if len(parts) > 2:
            method = parts[2]

        return cls(
            parts=parts,
            objective=objective,
            behavior=behavior,
            method=method,
            id=id_,
        )


class MaecMetadata(FrozenModel):
    analysis_conclusion: Optional[str] = Field(None, alias="analysis-conclusion")
    analysis_conclusion_ov: Optional[str] = Field(None, alias="analysis-conclusion-ov")
    malware_family: Optional[str] = Field(None, alias="malware-family")
    malware_category: Optional[str] = Field(None, alias="malware-category")
    malware_category_ov: Optional[str] = Field(None, alias="malware-category-ov")
    model_config = ConfigDict(frozen=True, populate_by_name=True)


class RuleMetadata(FrozenModel):
    name: str
    namespace: Optional[str] = None
    authors: tuple[str, ...]
    scopes: capa.rules.Scopes
    attack: tuple[AttackSpec, ...] = Field(alias="att&ck")
    mbc: tuple[MBCSpec, ...]
    references: tuple[str, ...]
    examples: tuple[str, ...]
    description: str

    lib: bool = Field(False, alias="lib")
    is_subscope_rule: bool = Field(False, alias="capa/subscope-rule")
    maec: MaecMetadata

    @classmethod
    def from_capa(cls, rule: capa.rules.Rule) -> "RuleMetadata":
        return cls(
            name=rule.meta.get("name"),
            namespace=rule.meta.get("namespace"),
            authors=rule.meta.get("authors", ()),
            scopes=capa.rules.Scopes.from_dict(rule.meta.get("scopes")),
            attack=tuple(map(AttackSpec.from_str, rule.meta.get("att&ck", []))),  # type: ignore  # Pydantic alias att&ck; populate_by_name=True
            mbc=tuple(map(MBCSpec.from_str, rule.meta.get("mbc", []))),
            references=rule.meta.get("references", []),
            examples=rule.meta.get("examples", []),
            description=rule.meta.get("description", ""),
            lib=rule.meta.get("lib", False),
            is_subscope_rule=rule.meta.get("capa/subscope-rule", False),  # type: ignore  # Pydantic alias capa/subscope-rule; populate_by_name=True
            maec=MaecMetadata(
                analysis_conclusion=rule.meta.get("maec/analysis-conclusion"),  # type: ignore  # Pydantic alias analysis-conclusion
                analysis_conclusion_ov=rule.meta.get("maec/analysis-conclusion-ov"),  # type: ignore  # Pydantic alias
                malware_family=rule.meta.get("maec/malware-family"),  # type: ignore  # Pydantic alias malware-family
                malware_category=rule.meta.get("maec/malware-category"),  # type: ignore  # Pydantic alias malware-category
                malware_category_ov=rule.meta.get("maec/malware-category-ov"),  # type: ignore  # Pydantic alias
            ),
        )

    model_config = ConfigDict(frozen=True, populate_by_name=True)


class RuleMatches(FrozenModel):
    """
    args:
        meta: the metadata from the rule
        source: the raw rule text
    """

    meta: RuleMetadata
    source: str
    matches: tuple[tuple[frz.Address, Match], ...]


class RuleVerdictModel(Model):
    """
    one three-valued verdict for a rule at one scope location.

    a definite conclusion holds for every completion of the suspicious facts;
    an undecided verdict carries the human-readable reason (dependency on
    suspicious occurrences, or an exceeded solving budget).
    """

    verdict: Literal["definite match", "definite no match", "undecided"]
    reason: Optional[str] = None
    # completion witnesses: occurrence ids that would be present / absent for the shown outcome.
    witness_present: tuple[int, ...] = ()
    witness_absent: tuple[int, ...] = ()


class SuspiciousOccurrenceModel(Model):
    id: int
    scope: str
    address: frz.Address
    feature: frzf.Feature


def validate_uncertainty_references(
    evidence: tuple["SuspiciousOccurrenceModel", ...],
    verdicts: dict[str, tuple[tuple[frz.Address, "RuleVerdictModel"], ...]],
) -> None:
    """
    shared integrity check for the uncertainty side-channel.

    one boundary guards every entry point (JSON load, ``from_capa``, ``to_capa``,
    protobuf read and write):
      - evidence ids are unique within the report (they may be sparse),
      - a witness never lists the same id as both present and absent,
      - every witness id resolves to an evidence entry of this report.

    raises ``ValueError`` when a report would be delivered with dangling or
    contradictory references.
    """
    ids: set[int] = set()
    seen_observations: dict[tuple, int] = {}
    for entry in evidence:
        if entry.id < 0:
            raise ValueError(f"suspicious evidence id must be non-negative, got {entry.id}")
        if entry.id in ids:
            raise ValueError(f"duplicate suspicious evidence id {entry.id}")
        ids.add(entry.id)

        # one observation carries exactly one id; otherwise the report collapses two
        # labels onto one boolean variable when it is reloaded.
        key = (entry.scope, entry.feature, entry.address)
        if key in seen_observations:
            raise ValueError(
                f"suspicious evidence id {entry.id} repeats the observation already recorded "
                f"under id {seen_observations[key]}"
            )
        seen_observations[key] = entry.id

    for rule_name, entries in verdicts.items():
        for address, verdict in entries:
            both = set(verdict.witness_present) & set(verdict.witness_absent)
            if both:
                raise ValueError(
                    f"rule {rule_name!r} at {address!r}: witness id(s) {sorted(both)} listed as both present and absent"
                )
            for group_name, group in (("present", verdict.witness_present), ("absent", verdict.witness_absent)):
                missing = sorted(set(group) - ids)
                if missing:
                    raise ValueError(
                        f"rule {rule_name!r} at {address!r}: witness ({group_name}) references "
                        f"unknown evidence id(s) {missing}"
                    )
            if len(set(verdict.witness_present)) != len(verdict.witness_present) or len(
                set(verdict.witness_absent)
            ) != len(verdict.witness_absent):
                raise ValueError(f"rule {rule_name!r} at {address!r}: witness ids must not repeat")


class UncertaintyDocument(Model):
    """
    the three-valued companion of :class:`ResultDocument`.

    ``evidence`` preserves the suspicious occurrences (their scope, feature and
    address) so the analysis can be reloaded and re-solved. ``verdicts`` lists,
    per rule, the verdict at every scope location where the rule was a candidate,
    including definite no-matches and undecided results that never appear in the
    regular ``rules`` mapping.

    evidence ids are unique within one document (they may be sparse), and every
    witness id must resolve to one of those evidence entries.
    """

    evidence: tuple[SuspiciousOccurrenceModel, ...]
    verdicts: dict[str, tuple[tuple[frz.Address, RuleVerdictModel], ...]]
    max_support: int

    @model_validator(mode="after")
    def check_witness_references(self) -> "UncertaintyDocument":
        validate_uncertainty_references(self.evidence, self.verdicts)
        return self


class ResultDocument(FrozenModel):
    meta: Metadata
    rules: dict[str, RuleMatches]
    # present only when the analysis was run with suspicious evidence;
    # omitted (and excluded from JSON) otherwise, preserving the classic document shape.
    uncertainty: Optional[UncertaintyDocument] = None

    @classmethod
    def from_capa(
        cls,
        meta: Metadata,
        rules: RuleSet,
        capabilities,
        uncertain_verdicts=None,
        suspicious_evidence=None,
        max_support: Optional[int] = None,
    ) -> "ResultDocument":
        """
        build a result document from the engine output.

        ``capabilities`` may be either the classic ``MatchResults`` mapping or a
        :class:`capa.capabilities.common.Capabilities` instance. in the latter
        case the uncertainty side-channel (verdicts, suspicious evidence, and the
        solving budget) is carried into the document automatically, so a report
        can be re-serialized without losing anything.
        """
        from capa.capabilities.common import Capabilities

        if isinstance(capabilities, Capabilities):
            if uncertain_verdicts is None:
                uncertain_verdicts = capabilities.uncertain_verdicts
            if suspicious_evidence is None:
                suspicious_evidence = capabilities.suspicious_evidence
            if max_support is None:
                max_support = capabilities.max_support
            capabilities = capabilities.matches

        rule_matches: dict[str, RuleMatches] = {}
        for rule_name, matches in capabilities.items():
            rule = rules[rule_name]

            if rule.meta.get("capa/subscope-rule"):
                continue

            rule_matches[rule_name] = RuleMatches(
                meta=RuleMetadata.from_capa(rule),
                source=rule.definition,
                matches=tuple(
                    (frz.Address.from_capa(addr), Match.from_capa(rules, capabilities, match))
                    for addr, match in matches
                ),
            )

        uncertainty = None
        if suspicious_evidence is not None:
            evidence_models = tuple(
                SuspiciousOccurrenceModel(
                    id=occurrence.id,
                    scope=occurrence.scope,
                    address=frz.Address.from_capa(occurrence.address),
                    feature=frzf.feature_from_capa(occurrence.feature),
                )
                for occurrence in suspicious_evidence.occurrences
            )

            verdict_models: dict[str, tuple[tuple[frz.Address, RuleVerdictModel], ...]] = {}
            for rule_name, entries in (uncertain_verdicts or {}).items():
                if rule_name not in rules or rules[rule_name].meta.get("capa/subscope-rule"):
                    continue
                verdict_models[rule_name] = tuple(
                    (
                        frz.Address.from_capa(address),
                        RuleVerdictModel(
                            verdict=verdict.verdict.value,
                            reason=verdict.reason,
                            witness_present=tuple(sorted(verdict.witness_present)),
                            witness_absent=tuple(sorted(verdict.witness_absent)),
                        ),
                    )
                    for address, verdict in entries
                )

            uncertainty = UncertaintyDocument(
                evidence=evidence_models,
                verdicts=verdict_models,
                max_support=(max_support if max_support is not None else capa.uncertainty.DEFAULT_MAX_SUPPORT),
            )

        return ResultDocument(meta=meta, rules=rule_matches, uncertainty=uncertainty)

    def to_capa(self) -> tuple[Metadata, "Capabilities"]:
        from capa.capabilities.common import Capabilities

        matches: dict[str, list[tuple[capa.features.address.Address, capa.features.common.Result]]] = (
            collections.defaultdict(list)
        )

        # this doesn't quite work because we don't have the rule source for rules that aren't matched.
        rules_by_name = {
            rule_name: capa.rules.Rule.from_yaml(rule_match.source) for rule_name, rule_match in self.rules.items()
        }

        for rule_name, rule_match in self.rules.items():
            for addr, match in rule_match.matches:
                result: capa.engine.Result = match.to_capa(rules_by_name)

                matches[rule_name].append((addr.to_capa(), result))

        uncertain_verdicts = None
        suspicious_evidence = None
        max_support = None
        if self.uncertainty is not None:
            # same boundary as the JSON/protobuf loaders: refuse to hand back a
            # Capabilities object whose witnesses dangle or are ambiguous.
            validate_uncertainty_references(self.uncertainty.evidence, self.uncertainty.verdicts)

            suspicious_evidence = capa.uncertainty.SuspiciousEvidence(
                capa.uncertainty.SuspiciousOccurrence(
                    id=entry.id,
                    scope=entry.scope,
                    feature=entry.feature.to_capa(),
                    address=entry.address.to_capa(),
                )
                for entry in self.uncertainty.evidence
            )

            uncertain_verdicts = {
                rule_name: [
                    (
                        address.to_capa(),
                        capa.uncertainty.RuleVerdict(
                            verdict=capa.uncertainty.Verdict(verdict.verdict),
                            reason=verdict.reason,
                            witness_present=frozenset(verdict.witness_present),
                            witness_absent=frozenset(verdict.witness_absent),
                        ),
                    )
                    for address, verdict in entries
                ]
                for rule_name, entries in self.uncertainty.verdicts.items()
            }
            max_support = self.uncertainty.max_support

        if isinstance(self.meta.analysis, StaticAnalysis):
            capabilities = Capabilities(
                matches,
                self.meta.analysis.feature_counts,
                self.meta.analysis.library_functions,
                uncertain_verdicts=uncertain_verdicts,
                suspicious_evidence=suspicious_evidence,
                max_support=max_support,
            )
        elif isinstance(self.meta.analysis, DynamicAnalysis):
            capabilities = Capabilities(
                matches,
                self.meta.analysis.feature_counts,
                uncertain_verdicts=uncertain_verdicts,
                suspicious_evidence=suspicious_evidence,
                max_support=max_support,
            )
        else:
            assert_never(self.meta.analysis)

        return self.meta, capabilities

    @classmethod
    def from_file(cls, path: Path) -> "ResultDocument":
        report = load_json_from_path(path)
        return cls.model_validate(report)
