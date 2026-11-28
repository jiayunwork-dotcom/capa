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
terminal demonstration of the uncertainty report round trip.

it loads the rules and suspicious evidence from the static matcher fixture
`tests/fixtures/matcher/static/uncertain.yml`, collects three-valued verdicts,
serializes the report (JSON and protobuf), reloads it into `Capabilities`, and
shows that every witness id still resolves to the same evidence entry.

run with::

    python3 scripts/demo-report-roundtrip.py
"""

from __future__ import annotations

import sys
import json
from pathlib import Path

# allow running straight from the source tree, and reuse the fixture loaders
# that live next to the tests.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import test_match_fixtures as fixtures  # noqa: E402

import capa.rules  # noqa: E402
import capa.render.proto  # noqa: E402
import capa.capabilities.common  # noqa: E402
import capa.render.result_document as rd  # noqa: E402


def banner(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def metadata():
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
            base_address=capa.features.freeze.Address.from_capa(capa.features.address.AbsoluteVirtualAddress(0x401000)),
            layout=rd.StaticLayout(functions=()),
            feature_counts=rd.StaticFeatureCounts(file=0, functions=()),
            library_functions=(),
        ),
    )


def show_witnesses(doc: rd.ResultDocument, label: str) -> None:
    print(f"  {label}:")
    assert doc.uncertainty is not None
    evidence = {entry.id: entry for entry in doc.uncertainty.evidence}
    for rule_name in sorted(doc.uncertainty.verdicts):
        for address, verdict in doc.uncertainty.verdicts[rule_name]:
            print(f"    {rule_name!r} @ {address.value:#x}: {verdict.verdict} (budget={doc.uncertainty.max_support})")
            for occurrence_id in verdict.witness_present:
                entry = evidence[occurrence_id]
                print(f"      witness_present {occurrence_id:2d} -> evidence {entry.id:2d} {entry.feature}")
            for occurrence_id in verdict.witness_absent:
                entry = evidence[occurrence_id]
                print(f"      witness_absent  {occurrence_id:2d} -> evidence {entry.id:2d} {entry.feature}")


def main() -> None:
    # pick a fixture whose witness exercises both groups (kept and excluded evidence).
    fixture = next(
        f
        for f in fixtures.FIXTURES
        if f.suspicious_evidence is not None and f.name == "uncertain-some-with-suspicious-children"
    )

    banner("1. collect three-valued verdicts from uncertain.yml")
    capabilities = capa.capabilities.common.find_capabilities(
        fixture.ruleset,
        fixture.extractor,
        disable_progress=True,
        suspicious_evidence=fixture.suspicious_evidence,
    )
    one = rd.ResultDocument.from_capa(metadata(), fixture.ruleset, capabilities)
    show_witnesses(one, "original report")

    banner("2. round trip through JSON")
    payload = json.loads(one.model_dump_json(exclude_none=True))
    two = rd.ResultDocument.model_validate(payload)
    show_witnesses(two, "after JSON")

    banner("3. round trip through protobuf -> Capabilities -> report")
    data = capa.render.proto.doc_to_pb2(one).SerializeToString(deterministic=True)
    print(f"  serialized report: {len(data)} bytes")
    three = capa.render.proto.doc_from_pb2(capa.render.proto.capa_pb2.ResultDocument.FromString(data))
    meta, caps = three.to_capa()
    four = rd.ResultDocument.from_capa(meta, fixture.ruleset, caps)
    show_witnesses(four, "after proto -> Capabilities")

    banner("4. witness targets are stable")
    assert one == two == three == four
    ids_one = {entry.id: entry.feature for entry in one.uncertainty.evidence}
    ids_four = {entry.id: entry.feature for entry in four.uncertainty.evidence}
    assert ids_one == ids_four
    for rule_name, entries in one.uncertainty.verdicts.items():
        for (_, verdict_one), (_, verdict_four) in zip(entries, four.uncertainty.verdicts[rule_name]):
            assert set(verdict_one.witness_present) == set(verdict_four.witness_present)
            assert set(verdict_one.witness_absent) == set(verdict_four.witness_absent)
            # every witness id points at the same evidence entry in both reports.
            for occurrence_id in verdict_one.witness_present:
                assert ids_one[occurrence_id] == ids_four[occurrence_id]
    print("  JSON and protobuf round trips preserve verdicts, reasons, budget and witness targets.")


if __name__ == "__main__":
    main()
