# capa usage

See `capa -h` for all supported arguments and usage examples.

## Ways to consume capa output

| Method | Output / interface | Typical use |
|--------|--------------------|-------------|
| **CLI** | Text (default, `-v`, `-vv`), JSON (`-j`), or other formats | Scripting, CI, one-off analysis |
| [**IDA Pro**](https://github.com/mandiant/capa/tree/master/capa/ida/plugin) | capa Explorer plugin inside IDA | Interactive analysis with jump-to-address |
| [**Ghidra**](https://github.com/mandiant/capa/tree/master/capa/ghidra/plugin) | capa Explorer plugin inside Ghidra | Interactive analysis with Ghidra integration |
| [**Binary Ninja**](https://github.com/mandiant/capa/tree/master/capa/features/extractors/binja) | capa run using Binary Ninja as the analysis backend | Interactive analysis with Binary Ninja integration |
| [**Dynamic (Sandbox)**](https://www.mandiant.com/resources/blog/dynamic-capa-executable-behavior-cape-sandbox) | capa run on dynamic sandbox report (CAPE, VMRay, etc.) | Dynamic analysis of sandbox output |
| [**Web (capa Explorer)**](https://mandiant.github.io/capa/explorer/) | Web UI (upload JSON or load from URL) | Sharing results, viewing from VirusTotal or similar |

## Default vs verbose output

By default, capa shows only *top-level* rule matches: capabilities that are not already implied by another displayed rule. For example, if a rule "persist via Run registry key" matches and it *contains* a match for "set registry value", the default output lists only "persist via Run registry key". This keeps the default output short while still reflecting all detected capabilities at the top level. Use **`-v`** to see all rule matches, including nested ones. Use **`-vv`** for an even more detailed view that shows how each rule matched.

## tips and tricks

### only run selected rules
Use the `-t` option to run rules with the given metadata value (see the rule fields `rule.meta.*`).
For example, `capa -t william.ballenthin@mandiant.com` runs rules that reference Willi's email address (probably as the author), or
`capa -t communication` runs rules with the namespace `communication`.

### only analyze selected functions
Use the `--restrict-to-functions` option to extract capabilities from only a selected set of functions. This is useful for analyzing 
large functions and figuring out their capabilities and their address of occurrence; for example: PEB access, RC4 encryption, etc.

To use this, you can copy the virtual addresses from your favorite disassembler and pass them to capa as follows:
`capa sample.exe --restrict-to-functions 0x4019C0,0x401CD0`. If you add the `-v` option then capa will extract the interesting parts of a function for you.

### only analyze selected processes
Use the `--restrict-to-processes` option to extract capabilities from only a selected set of processes. This is useful for filtering the noise 
generated from analyzing non-malicious processes that can be reported by some sandboxes, as well as reduce the execution time 
by not analyzing such processes in the first place.

To use this, you can pick the PIDs of the processes you are interested in from the sandbox-generated process tree (or from the sandbox-reported malware PID) 
and pass that to capa as follows: `capa report.log --restrict-to-processes 3888,3214,4299`. If you add the `-v` option then capa will tell you 
which threads perform what actions (encrypt/decrypt data, initiate a connection, etc.).

### IDA Pro plugin: capa explorer
Please check out the [capa explorer documentation](/capa/ida/plugin/README.md).

### save time by reusing .viv files
Set the environment variable `CAPA_SAVE_WORKSPACE` to instruct the underlying analysis engine to 
cache its intermediate results to the file system. For example, vivisect will create `.viv` files.
Subsequently, capa may run faster when reprocessing the same input file.
This is particularly useful during rule development as you repeatedly test a rule against a known sample.

## suspicious evidence and three-valued verdicts

When static analysis cannot confirm a fact (for example, a decoded call target or a
reconstructed string), capa can keep it as a *suspicious occurrence* instead of treating
it as a confirmed feature or dropping it. For each rule at each scope location it then
reports one of three verdicts:

- `definite match`: true for every completion that keeps or drops the suspicious occurrences,
- `definite no match`: false for every completion,
- `undecided`: true for some completions and false for others, or the solver's support
  budget was exceeded (the verdict carries a `reason`).

These verdicts are stored in the optional `uncertainty` section of the result document,
alongside the evidence itself (id, scope, address, feature), the solving budget
(`max_support`), and per-verdict *witnesses*. Each witness has two id groups:
`witness_present` / `witness_absent`, listing the suspicious occurrences that the
witness keeps / excludes. Ids are unique within one report (gaps are allowed) and are
never re-assigned by reordering the evidence list, so a witness keeps pointing at the
same evidence after a JSON or protobuf round trip.

Reports that were produced without suspicious evidence keep the classic shape: the
`uncertainty` key is omitted from JSON and the field is absent from the protobuf wire
format, so older capa readers continue to read the metadata and ordinary matches.

### report round trips

`ResultDocument.to_capa()` reloads a report into a
`capa.capabilities.common.Capabilities` object, including the three-valued verdicts,
evidence and solving budget, and `ResultDocument.from_capa()` writes it back out:

```python
from pathlib import Path

import capa.rules
import capa.render.proto
import capa.render.result_document as rd

doc = rd.ResultDocument.from_file(Path("report.json"))
meta, capabilities = doc.to_capa()

# capabilities.uncertain_verdicts: rule -> [(address, RuleVerdict)]
# capabilities.suspicious_evidence: the suspicious occurrences, with their ids
# capabilities.max_support: the budget the analysis ran with

restored = rd.ResultDocument.from_capa(meta, ruleset, capabilities)
```

The same information survives the protobuf format via
`capa.render.proto.doc_to_pb2(doc)` and `capa.render.proto.doc_from_pb2(pb)`.
A report with duplicate evidence ids, a witness that lists one id as both present and
absent, or a witness that references an evidence id not present in the report is
rejected with a `ValueError` before it is delivered.
