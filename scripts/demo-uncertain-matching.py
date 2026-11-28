#!/usr/bin/env python3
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
terminal demonstration of three-valued matching over suspicious evidence.

static analysis sometimes cannot confirm a decoded call target or a
reconstructed string. instead of treating such observations as facts (or
dropping them), capa can keep them as *suspicious occurrences* and answer for
each rule whether it:

  - definitely matches   (true for every completion of the suspicious facts),
  - definitely does not   (false for every completion), or
  - is undecided          (the completion decides).

run with::

    python3 scripts/demo-uncertain-matching.py

the demo is fully synthetic (no sample file is needed).
"""

from __future__ import annotations

import sys
from pathlib import Path

# allow running straight from the source tree, including under `python -I`
# (isolated mode does not pick up user site-packages).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import textwrap

import capa.rules
import capa.engine
import capa.features.insn
import capa.features.common
from capa.uncertainty import (
    SuspiciousEvidence,
    SuspiciousOccurrence,
)
from capa.features.address import AbsoluteVirtualAddress

ADDR = AbsoluteVirtualAddress(0x401000)
N = capa.features.insn.Number


def rule(name: str, features_yaml: str) -> capa.rules.Rule:
    return capa.rules.Rule.from_yaml(
        textwrap.dedent(
            f"""
        rule:
          meta:
            name: {name}
            scopes:
              static: function
              dynamic: unsupported
          features:
{features_yaml}
    """
        )
    )


def banner(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def show(outcome, ruleset) -> None:
    for name in sorted(outcome.verdicts):
        verdict = outcome.verdicts[name]
        line = f"  {name:32s} -> {verdict.verdict.value}"
        if verdict.reason:
            line += f"  ({verdict.reason})"
        print(line)


def main() -> None:
    banner("1. shared existence: A or not A / A and not A over one suspicious occurrence")
    rules = [
        rule(
            "A or not A",
            "            - or:\n              - number: 7\n              - not:\n                - number: 7\n",
        ),
        rule(
            "A and not A",
            "            - and:\n              - number: 7\n              - not:\n                - number: 7\n",
        ),
    ]
    evidence = SuspiciousEvidence([SuspiciousOccurrence(0, "function", N(7), ADDR)])
    outcome = capa.rules.RuleSet(rules).match_uncertain(capa.rules.Scope.FUNCTION, {}, ADDR, evidence)
    show(outcome, None)

    banner("2. and / or / some / count under one completion model")
    rules = [
        rule("needs-1-and-2", "            - and:\n              - number: 1\n              - number: 2\n"),
        rule("needs-1-or-2", "            - or:\n              - number: 1\n              - number: 2\n"),
        rule(
            "two-of-three",
            "            - 2 or more:\n              - number: 1\n              - number: 2\n              - number: 3\n",
        ),
        rule("count-one-twice", "            - count(number(1)): 2\n"),
    ]
    confirmed = {N(1): {ADDR}}
    evidence = SuspiciousEvidence([
        SuspiciousOccurrence(0, "function", N(1), AbsoluteVirtualAddress(0x401002)),
        SuspiciousOccurrence(1, "function", N(2), ADDR),
        SuspiciousOccurrence(2, "function", N(3), ADDR),
        SuspiciousOccurrence(0, "function", N(1), AbsoluteVirtualAddress(0x401002)),  # duplicate, ignored
    ])
    outcome = capa.rules.RuleSet(rules).match_uncertain(capa.rules.Scope.FUNCTION, confirmed, ADDR, evidence)
    show(outcome, None)

    banner("3. match dependencies share the same completion")
    base = rule("base rule", "            - number: 100\n")
    dependent = rule("dependent rule", "            - match: base rule\n")
    correlated = rule(
        "R or not R",
        "            - or:\n              - match: base rule\n              - not:\n                - match: base rule\n",
    )
    ruleset = capa.rules.RuleSet([base, dependent, correlated])
    evidence = SuspiciousEvidence([SuspiciousOccurrence(0, "function", N(100), ADDR)])
    outcome = ruleset.match_uncertain(capa.rules.Scope.FUNCTION, {}, ADDR, evidence)
    show(outcome, ruleset)
    print(
        "  base and dependent reference the exact same expression:",
        outcome.rule_exprs["base rule"] == outcome.rule_exprs["dependent rule"],
    )

    banner("4. one suspicious string drives both a substring and a regex (one variable)")
    string_rule = rule(
        "substring-and-regex",
        "            - and:\n              - substring: abc\n              - string: /abc/\n",
    )
    evidence = SuspiciousEvidence([SuspiciousOccurrence(0, "function", capa.features.common.String("zabcz"), ADDR)])
    outcome = capa.rules.RuleSet([string_rule]).match_uncertain(capa.rules.Scope.FUNCTION, {}, ADDR, evidence)
    show(outcome, None)
    print("  expression support (single shared occurrence id):", outcome.rule_exprs["substring-and-regex"].support)

    banner("5. solving budget: too many variables -> undecided with a reason")
    big = capa.rules.Rule(
        name="13-wide-or",
        scopes=capa.rules.Scopes(static=capa.rules.Scope.FUNCTION),
        statement=capa.engine.Or([N(i) for i in range(13)]),
        meta={"name": "13-wide-or", "scopes": {"static": "function"}},
    )
    evidence = SuspiciousEvidence([
        SuspiciousOccurrence(i, "function", N(i), AbsoluteVirtualAddress(ADDR + i)) for i in range(13)
    ])
    outcome = capa.rules.RuleSet([big]).match_uncertain(capa.rules.Scope.FUNCTION, {}, ADDR, evidence, max_support=12)
    show(outcome, None)

    banner("6. no suspicious evidence: classic two-valued semantics are unchanged")
    plain = capa.rules.RuleSet([rule("plain", "            - number: 1\n")])
    outcome = plain.match_uncertain(capa.rules.Scope.FUNCTION, {N(1): {ADDR}}, ADDR, SuspiciousEvidence())
    show(outcome, plain)
    print()
    print("legend: 'definite match' and 'definite no match' hold for every completion;")
    print("        'undecided' depends on which suspicious occurrences are kept.")


if __name__ == "__main__":
    main()
