# Reading evidence.csv

Each row codes a published comparison, using only the systems retained in this review. The six reference rows cover five papers. The 14 index rows cover 13 papers and use the identifiers in panels.csv. The four separate rows cover two papers. The three AIChipBench analyses share a study. Row counts describe reporting practices within these sets. They give no estimate of field prevalence.

The codes are Y (documented), N (documented contrary condition), U (undetermined from the cited evidence) and P (partial). Interpret them separately. No composite quality score is implied.

| Field | Coding rule |
| --- | --- |
| fixed_submission | Both checks classify the same submitted artifact within an attempt. This can include downstream processing. DUET fixes the final proof per initial plan, even though agents may edit its assertion. Feedback interventions can change submissions across arms. Deadline comparisons can change the submitted circuit. |
| external_check | A separately described scoring run, evaluator, downstream evaluation or review examines the delivered output. N means both labels come from the same measurement or proof. A rerun may reuse every test seen in search. |
| hidden_final | Some required part of acceptance explicitly withholds test inputs or executable checks from the agent. N means the reported checks use accessible test procedures, diagnostics or measurements throughout. U applies when separation or independent review leaves test visibility uncertain. Hidden checks may precede the last stage. The code says nothing about training contamination. |
| trace_example | The cited material documents at least one concrete search action and its consequence in the included setting. A protocol diagram, aggregate repair curve, terminal score or example from an excluded arm does not suffice. U leaves availability unresolved. An example does not establish access to complete logs. |
| task_results | The cited results identify both endpoint counts for every retained system and task, allowing exact reconstruction from rounded entries where possible. N denotes coarser reporting in these tables or figures. Separate repositories were not graded. Counts per task need not identify individual attempts. |
| budget_basis, repeats | Caps refer to the stated resource within a task. Equal caps do not establish equal expenditure. Numeric entries count reported outcomes per task and setting. A single endpoint per task does not establish that the authors ran the workflow only once. Named instances and blocks preserve the original sampling unit. Repair steps and routing seeds do not count as new agent attempts. |
| visible_feedback, editable_inputs | Distinguish information available during search, changes permitted to the candidate or verification artifact, and restrictions on the final evaluator. Actual tool use and enforcement require separate evidence. |
| bib_key, source, pdf_page, locator | The bibliography key identifies the study. The URL points to a versioned PDF at the principal result. Locators also identify protocol and case evidence. Page numbers count PDF pages from one. LocalV uses the arXiv manuscript identified in the OpenReview bibliography entry. |

## Findings

All six reference comparisons describe a separate check of the submitted output. Four explicitly withhold test inputs or executable checks. SDC repair uses reference comparison and expert review, and AnalogLayoutWorld introduces trusted grading files after submission. Neither description establishes whether the agent has already seen the tests. Five comparisons repeat attempts per task. SDC repair reports rounded five-run means, so exact pooled counts cannot be recovered.

Among the 14 index comparisons, five describe a separate assessment. None establishes a withheld test component under the rule above. Nine use feedback from the reported procedures and five leave visibility uncertain. Five identify both endpoint counts for every retained system and task (009a, 058a, 075a, 082a and 150a), compared with none of the six reference results. Three index comparisons report repeated samples (075a, 096a and 143a). Only 075a combines repeated sampling and task-level counts for both endpoints.

We located concrete examples of agent actions and outcomes in five reference comparisons and two index comparisons. These are lower bounds on documented examples in the material examined. They do not measure how often the illustrated mechanisms occur.
