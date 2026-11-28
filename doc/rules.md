### rules

capa uses a collection of rules to identify capabilities within a program.
The [github.com/mandiant/capa-rules](https://github.com/mandiant/capa-rules) repository contains hundreds of standard library rules that are distributed with capa.

When you download a standalone version of capa, this standard library is embedded within the executable and capa will use these rules by default:

```console
$ capa suspicious.exe
```

However, you may want to modify the rules for a variety of reasons:

  - develop new rules to find behaviors,
  - tweak existing rules to reduce false positives,
  - collect a private selection of rules not shared publicly.

Or, you may want to use capa as a Python library within another application.

In these scenarios, you must provide the rule set to capa as a directory on your file system. Do this using the `-r`/`--rules` parameter:

```console
$ capa --rules /local/path/to/rules suspicious.exe
```

You can download the standard set of rules as ZIP or TGZ archives from the [capa-rules release page](https://github.com/mandiant/capa-rules/releases).

Note that you must use match the rules major version with the capa major version, i.e., use `v1` rules with `v1` of capa.
This is so that new versions of capa can update rule syntax, such as by adding new fields and logic.

Otherwise, using rules with a mismatched version of capa may lead to errors like:

```
$ capa --rules /path/to/mismatched/rules suspicious.exe
ERROR:lint:invalid rule: injection.yml: invalid rule: unexpected statement: instruction
```                

You can check the version of capa you're currently using like this:
                         
```console
$ capa --version
capa 10.0.0
```

#### ordered call sequences (dynamic analysis)

Dynamic rules can express an *ordered* chain of conditions with a `sequence`
statement. Each segment of a sequence is evaluated against the features of
exactly one call, so unlike a `span of calls` rule the order of the calls
matters: the segments must be satisfied by strictly increasing calls within the
same thread.

`sequence` is available in dynamic `thread` rules (and inside a `thread`
subscope of `process`/`file` rules). It requires:

  - at least two ordered segments, and
  - a `max-span` positive integer: a chain at call positions
    `p0, p1, ..., pn` (numbered from zero in extractor traversal order) is
    accepted only when `pn - p0 < max-span`.

Each segment supports the same grammar as a `call` rule, including `api`,
`string`, `and`, `or`, `not`, `count(...)`, and `match` references to call-scoped
rules or namespaces.

```yaml
rule:
  meta:
    name: open then write a file
    scopes:
      static: unsupported
      dynamic: thread
  features:
    - and:
      - sequence:
        - max-span: 8
        - api: CreateFileW
        - and:
            - api: WriteFile
            - string: "payload"
        - api: CloseHandle
```

capa reports one match for every call that can end a complete chain. When
several chains end at the same call, the chain with the lexicographically
smallest position tuple is selected and its per-segment call addresses and
condition evidence are recorded in the result document. Chains never combine
calls from different threads, processes, or analyses.
