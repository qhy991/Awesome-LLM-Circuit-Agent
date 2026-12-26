# Venue title audit

On 26 December 2026 we checked how much a reading list and a title search could miss. The [venue ledger](venue.csv) holds one record per DBLP publication key. It keeps titles that fail the keyword filter so readers can check the filter. This is a separate check of coverage. It leaves the dated sample, original screening decisions and quantitative comparisons unchanged.

## Sources and coverage

We requested 24 annual tables of contents from the [DBLP publication search API](https://api.dblp.org/search/publ/api). The query used `format=json`, `h=1000` and `q=toc:db/{collection}/{name}/{name}{number}.bht:`. For conferences, use `conf` as the collection and the year as the number. The names are `dac`, `iccad`, `date` and `aspdac`. For journals use `journals`, with `tcad` volumes 42 to 45 and `todaes` volumes 28 to 31. For example, the [DAC 2024 query](https://api.dblp.org/search/publ/api?q=toc%3Adb%2Fconf%2Fdac%2Fdac2024.bht%3A&format=json&h=1000) returned 371 records, including one editorship.

For each response the number of records equaled the API's reported total. We retained records of type `Conference and Workshop Papers` or `Journal Articles`. Of 6,968 records, 15 were editorships, leaving 6,953 distinct keys and 6,953 distinct DOIs. Separate publications can describe the same system. Publication year follows the table of contents. An arXiv version may have appeared earlier.

| Venue | 2023 | 2024 | 2025 | 2026 | Keyword hits | Hits with title matches |
|---|---:|---:|---:|---:|---:|---:|
| [DAC](https://dblp.org/db/conf/dac/) | 322 | 370 | 456 | 593 | 173 | 9 |
| [ICCAD](https://dblp.org/db/conf/iccad/) | 200 | 239 | 311 | unavailable | 70 | 4 |
| [DATE](https://dblp.org/db/conf/date/) | 324 | 379 | 425 | 445 | 95 | 2 |
| [ASP-DAC](https://dblp.org/db/conf/aspdac/) | 127 | 157 | 222 | 214 | 46 | 4 |
| [TCAD](https://dblp.org/db/journals/tcad/) | 418 | 388 | 385 | 515 | 35 | 4 |
| [TODAES](https://dblp.org/db/journals/todaes/) | 105 | 106 | 100 | 152 | 38 | 3 |
| All available | 1,496 | 1,639 | 1,899 | 1,919 | 457 | 26 |

The [ICCAD 2026 query](https://api.dblp.org/search/publ/api?q=toc%3Adb%2Fconf%2Ficcad%2Ficcad2026.bht%3A&format=json&h=1000) returned no records. [TCAD volume 45](https://dblp.org/db/journals/tcad/tcad45.html) included issues 1 through 11. Other TCAD volumes covered issues 1 through 12, and all four TODAES volumes covered issues 1 through 6. DBLP can add or correct entries after the search date.

## Title screening and matching

The columns `venue`, `toc_year`, `volume` and `issue` identify the catalogue. Journal volume and issue are blank for conferences. The columns `dblp_key`, `title`, `doi` and `source` give each publication's metadata and record link. We decoded HTML entities and ran the following case-insensitive regular expression anywhere in each title. The first matching string is in `title_hit`.

```text
agent|llm|gpt|language[ -]models?|verilog|prompt|gen[ -]?ai|generative[ -]ai|rtlfixer|chat[ -]?eda
```

Independently of this filter, we compared all 6,953 titles with both title columns in the original 338 records and with six separately traced titles. We converted the strings to lowercase and removed characters outside `[a-z0-9]`. We also tried each venue title after stripping a leading session designation with the following case-insensitive pattern, followed by one space.

```text
^(?:\(invited paper\)|(?:invited(?: paper)?|late breaking results|special (?:research )?session|focus session|special day)(?::| -))
```

A normalized title match records the original title and link under `match_title` and `match_source`. The `match_id` field uses D001 through D338 for the original discovery table, counting data rows from one. Historical matches use bibliography keys from the set `chipgpt`, `chipnemo`, `autochip`, `feedback`, `mage` and `analogcoder`. The links identify the matching sources independently of their row numbers.

Of 457 keyword hits, 24 matched the original table and two matched historical titles. Searching without the keyword filter found six further title matches, including [NotSoTiny](https://dblp.org/rec/conf/dac/GhorabPGAMGK26). A paper can change its title between versions. The filter also retrieves papers on hardware for language model inference and on unrelated agents. These counts cannot estimate the number of omitted agents or the fraction of the field covered.

## Primary reports checked for feedback mechanisms

The `case_url` column links the versions we read for five examples beyond the original titles. The first three illustrate distinct uses of feedback in repair, sizing and test generation. The two TCAD cases test who reacts to an observation. We link each journal record to the corresponding preprint by system name, authors and task. The bibliography follows the arXiv metadata. ChatEDA lists He before Wu there and Wu before He on the PDF title page. Other title hits did not undergo uniform full-text review.

| Report | Observation used during search | Endpoint and limitation |
|---|---|---|
| [RTLFixer](https://arxiv.org/pdf/2311.16543v3#page=4), DAC 2024, Table 1 | Compiler errors guide code changes and retrieval of expert instructions. | The reported Quartus fix rate for ReAct changes from 0.799 to 0.985 with retrieval. Compilation alone leaves behavior unresolved. The introduction gives a different dataset size from the abstract and dataset description, so we retain rates. |
| [ADO-LLM](https://arxiv.org/pdf/2406.18770v2#page=4), ICCAD 2024, Tables 3 and 5 | Simulated examples inform one candidate per batch. Gaussian process Bayesian optimization supplies four more. | At 105 simulations the best hybrid point met all listed limits on each of two circuits. Initialization also changed. Best points give no estimate of repeatability. |
| [CorrectBench](https://arxiv.org/pdf/2411.08510v1#page=5), DATE 2025, Tables I and II | Disagreements across generated RTL implementations flag test scenarios for repair. | Across five runs on 156 tasks, a mean of 124.0 testbenches accepted the reference RTL and 109.4 also met the mutant agreement criterion. The evaluator compared verdicts against a reference testbench on ten mutants. |
| [ChatEDA](https://arxiv.org/pdf/2308.10204v4#page=12), TCAD 2024, p. 12 | AutoMage2 writes a script for the leon design on asap7. A negative final worst negative slack makes the script increase the clock period by one and rerun the flow. | The script stops at nonnegative slack. Its fixed branch requires no further call to the model. We use this example as context. |
| [LayoutCopilot](https://arxiv.org/pdf/2406.18873v3#page=11), TCAD 2025, pp. 6–8 and 11–12, Table V | A designer can send a proposed solution back for reanalysis. In the amplifier example, post-layout simulation revealed excessive parasitics. The designer requested priority routing and the model chose nets and priority values. | The designers also widened supply wires and stopped when simulation met their specifications. The human and model shared the work. The final result cannot isolate the effect of routing priorities. |
