# Reading the circuit decision catalogue

Each row in `decisions.csv` describes a selected workflow or explains the use of a background reference. The table accompanies both language editions. Use `bib_key` to find the source, `case` to identify the workflow, and `source_url` and `locator` to check the evidence. Page numbers count from the first page of the linked PDF. For LocalV (`ft200`), the locator uses the corresponding arXiv manuscript. The reading list (`repo`) links to a fixed commit.

The unit for literature counts is a distinct bibliography key. IC-Atlas (`atlas`) has separate rows because its digital and analog tracks change the object, time limit and acceptance procedure. A row can describe several linked decisions. The catalogue records the decisions discussed in the review, without enumerating every experimental arm. Two reports can cover the same system, as with AutoChip (`autochip`, `feedback`) and Dr. RTL (`drrtl`, `rtlopt`). Counts therefore describe the selected references. They cannot estimate the prevalence of methods among independent systems, individual runs or the wider literature.

## Scope and evidence

| Field or value | Interpretation |
|---|---|
| `domain` | `digital` covers RTL, high-level synthesis and digital physical design. `analog` includes analog and mixed-signal circuits. `mixed` spans both digital and analog tasks in one evaluation. `general` includes broad reviews and the reading list. |
| `scope=agent` | A reported workflow allows an LLM or a controller directing LLM calls to use an external observation to change a subsequent action. The controller can choose the next query, test, edit or workflow. This includes evaluated agents in benchmark papers and human-mediated tool use when the model decides how to respond. |
| `scope=benchmark` | The selected evidence describes tasks and grading. A sequence of checks by an evaluator alone supplies no evidence of adaptive model behavior. |
| `scope=context` | A survey, discovery source, historical comparison, training method or other comparator. For example, VClare's simulation-based selection compares already generated alternatives. This label refers to the use made of the source here. |
| `scope=unclear` | The source describes an agent and a check, but the cited material leaves the path from observation to the next decision unresolved. The role indicates the proposed activity. Omit these rows from agent counts. |
| `unknown` | The available evidence leaves this field unresolved. |
| `na` | This field falls outside the selected use of the reference. |

Read the stated protocol and examples before assigning a role. Record the source's observations and acceptance conditions separately. A task name, the word “agent”, a list of installed tools or a training reward alone cannot establish an adaptive decision. Triptych permits repeated repository queries but excludes simulator feedback in its baseline. VFlow uses a search controller to alter subsequent LLM workflows. AssertALL reports safeguards prompted by an audit of the link to RTL. For OptiLean, the independent rebuild is documented, while the precise return path to the proposing agent remains unclear in the cited sections.

The catalogue is a qualitative annotation of the cited material. An abstract locator supports only the stated high-level use. The classifications express a reading of reported methods, with no independent rerun or inter-annotator agreement estimate. A workflow can qualify here without supplying the paired counts required for the quantitative comparisons.

## Five dimensions and decision roles

| Column | Question to ask |
|---|---|
| `object` | Which file, circuit, check or plan can change? |
| `control` | Who chooses the next step and how can that choice be revised? |
| `feedback` | Which observation can inform that choice? Availability alone cannot establish that an agent read a report. |
| `knowledge` | What can inform later actions beyond the current observation, such as supplied constraints, session history, retrieved examples, persistent memory or training? A task specification by itself implies no transfer across tasks. |
| `acceptance` | What does the evaluator check or score on the returned artifact? For a context reference this field explains its use. A recorded criterion makes no claim that a submission passed it. |

Split `role` on `+`. Order carries no meaning. Assign `intent` for recovering a specification, `check` for constructing a verification artifact, `repair` for correcting a candidate, `optimize` for directing a search over parameters or objectives, `represent` for changing how a design is expressed or implemented, `coordinate` for choosing plans, branches or executors, and `tool` for implementing an EDA algorithm. Merely invoking a compiler does not qualify as building a tool. Retaining a trace alone does not constitute coordination.

## What the workflow could see

Assign a single `access` value for the selected comparison. Apply the following rules in order.

1. Use `withheld` when the protocol explicitly reserves at least one scored check, test implementation or result until after the decision. A visible design specification can coexist with a withheld bench. This label does not establish that every condition was secret, that training data were uncontaminated or that search had no related signal.
2. Use `visible` when a scored check or objective is available during search and the first rule does not apply. Rerunning a visible test for reporting still counts as visible. Further checks may remain undocumented.
3. Use `replay` when the source documents a separate assessment, such as a downstream tool run, reference review or independent simulation, and access to that assessment during search is unresolved. This includes expert adjudication of clock repairs and the external engineering checks in VeriPower.
4. Use `unknown` when the relation between the available feedback and the scoring procedure is unresolved. Use `na` outside the decision analysis.

The label concerns the recorded endpoint. For RTLFixer the row covers compilation. For BeyondDRC it covers the main held-out stress comparison. Other experiments in the same publications can expose different information. A reported held-out task split alone cannot establish that a running agent was denied the task's acceptance checks.

## Decisions that affect the counts

In [ChatEDA](https://arxiv.org/pdf/2308.10204v4#page=12), the generated script reads the final worst negative slack (WNS) and increases the clock period by one if WNS is negative. The branch is fixed when AutoMage2 writes the script. The example shows no later call in which the model receives WNS or a controller uses it to direct another model call. This specific example contributes to `context`.

In [LayoutCopilot](https://arxiv.org/pdf/2406.18873v3#page=6), the designer can request reanalysis of a proposal (pp. 6–8). In the amplifier example (pp. 11–12), the designer observes excessive parasitics after simulation and asks for priority routing. The model selects critical nets and their priorities from the netlist. The designers also widen supply wires and stop when the simulated performance meets their specifications. We code this case as `optimize` because the model chooses routing parameters and `visible` because the human–model workflow uses post-layout simulation during refinement. The report does not establish that the model read raw simulation output.

For `constrained`, [Section 3.4 of the PDF](https://arxiv.org/pdf/2612.11765v1#page=4) documents a separate post-route assessment. The callable timing tool returned pre-route metrics. Neither the archived traces nor the tool outputs show delivery of post-route measurements. The archive lacks the implementation of the intended visibility switch. We therefore use `replay`. The [arXiv landing-page abstract](https://arxiv.org/abs/2612.11765v1) states more strongly that the agent never sees the evaluation flow. Accepting that statement would give `withheld`. Neither reading establishes a controlled comparison between visibility conditions.

The earlier subset excludes both TCAD examples above. Only LayoutCopilot adds an agent reference. Each row below counts distinct agent keys. The two readings change only the classification of `constrained`.

| Agent keys | Evidence for access | Visible | Replay | Withheld | Unknown |
|---|---|---:|---:|---:|---:|
| Earlier 66 | PDF Sec. 3.4 | 41 | 12 | 11 | 2 |
| Earlier 66 | arXiv page abstract | 41 | 11 | 12 | 2 |
| Expanded 67 | PDF Sec. 3.4 | 42 | 12 | 11 | 2 |
| Expanded 67 | arXiv page abstract | 42 | 11 | 12 | 2 |

## Reproducing the counts

Run the following with Python 3 in the directory containing `decisions.csv`. Scope, access and role counts deduplicate bibliography keys within each category. Roles may overlap. The final breakdown by domain counts workflow rows, including both tracks of IC-Atlas.

```python
import csv
from collections import defaultdict

with open("decisions.csv", encoding="utf-8", newline="") as stream:
    rows = list(csv.DictReader(stream))

by_scope, by_access, by_role = (defaultdict(set) for _ in range(3))
roles_per_key = defaultdict(set)
for row in rows:
    key = row["bib_key"]
    by_scope[row["scope"]].add(key)
    if row["scope"] == "agent":
        by_access[row["access"]].add(key)
        for role in row["role"].split("+"):
            by_role[role].add(key)
            roles_per_key[key].add(role)

print(len(rows), len({row["bib_key"] for row in rows}))
for groups in (by_scope, by_access, by_role):
    print({name: len(keys) for name, keys in sorted(groups.items())})
print(sum(len(roles) > 1 for roles in roles_per_key.values()))
for period, exclude in (("earlier", {"chateda", "layoutcopilot"}), ("expanded", set())):
    for reading in ("PDF", "abstract"):
        counts = defaultdict(set)
        for row in rows:
            key = row["bib_key"]
            if key in exclude or row["scope"] != "agent":
                continue
            access = "withheld" if reading == "abstract" and key == "constrained" else row["access"]
            counts[access].add(key)
        print(period, reading, [len(counts[x]) for x in ("visible", "replay", "withheld", "unknown")])

for domain in ("digital", "analog", "mixed"):
    workflows = [row for row in rows if row["scope"] == "agent" and row["domain"] == domain]
    print(domain, len(workflows), {
        role: sum(role in row["role"].split("+") for row in workflows)
        for role in ("repair", "optimize")
    })
```
