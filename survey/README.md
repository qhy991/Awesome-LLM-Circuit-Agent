# When Does a Passing Circuit Stay Valid?

A Survey and Empirical Reanalysis of LLM Agents for Circuit Design  
Haiyan Qin, Beihang University

Open [main.pdf](main.pdf) to read the manuscript. Edit [main.tex](main.tex) and its section files to revise the paper. The paper uses first submissions for its chronology and cites the specific versions consulted. The literature search closed on 26 December 2026.

For works with a verified journal or conference record, the bibliography also links the version used for page and table references. We checked the works first posted in 2023–2025 and selected later publications. The years in the chronology still refer to first submissions. A preprint-only entry leaves publication status open.

Table 4 links selected public code repositories. Each link identifies a project. The experiments, access labels and evaluation criteria refer to the cited paper and its configuration. We did not run these repositories.

## Build the paper

Use pdfLaTeX and BibTeX from TeX Live. On minimal installations, check that the `placeins` and `needspace` packages are available for float placement and section breaks. Run the following commands inside this folder. Repeat the final pdfLaTeX command if references have changed.

```sh
pdflatex -no-shell-escape -halt-on-error main.tex
bibtex main
pdflatex -no-shell-escape -halt-on-error main.tex
pdflatex -no-shell-escape -halt-on-error main.tex
pdflatex -no-shell-escape -halt-on-error main.tex
python3 export_arxiv.py
```

The exporter writes `circuit-agents-arxiv.zip` and `circuit-agents-arxiv-metadata.txt` to the parent folder. It embeds the section files and the compiled bibliography in `main.tex` and includes seven PDF graphics. The screening diagram is typeset directly in TeX. The submission archive places the following analysis files under `anc/`. TeX compilation is independent of Python.

## Reproduce the analysis

Run the following commands here with a standard Python 3 installation. They compute results from published tables and figures. They do not run design agents or electronic design tools.

```sh
python3 reanalyze.py
python3 chronology.py
```

### Check the new comparisons

- The [decision catalogue](data/decisions.csv) has 97 rows for 96 references. [Coding rules](data/codebook.md) include executable counting instructions. The two IC-Atlas workflows share one bibliography key. A system can appear in several publications.
- The [evidence table](data/evidence.csv) and its [definitions](data/evidence.md) describe six reference, fourteen index and four separate comparisons. A separate scoring procedure does not establish hidden tests. Of 174 exclusions in the original follow-up, 72 have STATIC as the primary reason, while 78 have no qualifying feedback.
- The [venue titles](data/venue.csv) and [search method](data/venue.md) document a separate coverage check. They do not enlarge the original screening denominator.
- [Counts by target and starting point](data/targets.csv) reproduce [AIChipBench Tables 26, 27, 29 and 30](https://arxiv.org/pdf/2611.33093v1#page=39). The same-target public rule measures agreement on observed tasks. Source public, final and eligibility rules exclude all tasks from the target architecture. Compare the final scores of every selected agent on the target alone. Table 16(a) pools all available starting points per decoder architecture. Table 16(b) restricts selection and evaluation to scaffold adaptation. Table 17 varies the source and target task sets independently with Gemma held out. The script also checks equal weighting of source architectures. These analyses draw on the same 480 attempts. The three splits share selection data.
- [Paired feedback outcomes](data/paired.csv) use [AIChipBench Table 34](https://arxiv.org/pdf/2611.33093v1#page=47). `output_only` and `full_state` are total passes under each condition. `full_only` and `output_only_pass` count passes unique to one condition. Subtract the latter from the former to recover the net gain of 151 passes across 384 matched attempts.

The default run cross-tabulates screening decisions A, B and C by runtime feedback. Of 205 screened follow-up reports, 120 have documented feedback. Only the 92 excluded reports in that subset enter the breakdown of primary reasons in Figure 2. The decision catalogue covers cited examples and uses a different denominator. Its access code can refer to withheld results as well as tests. In the evidence table `hidden_final` requires reserved inputs or executable checks.

### Check the results

- [Endpoint counts](data/checks.csv) contain 73 rows. The original 43 system rows include the specialist reported separately in AnalogLayoutWorld. Another 12 give four agents under three AIChipBench feedback settings. The 18 rows by AMS-LayoutBench circuit regroup the same 216 submissions as its four system rows. Do not add these rows together.
- In each study, selection loss gives the shortfall in final passes among systems tied for the highest initial count. A range spans the best and worst ways to resolve that tie. Reversals exclude pairs tied at either check. The task deletion bound uses each task's maximum possible contribution to each system.
- `reported_as` distinguishes counts, percentages, first-failure reconstructions and displayed means over five runs. Percentages preserve source precision. The script requires a unique compatible integer. The clock comparison uses displayed means only. Intermediate checks cover synthesis and timing for SILICONBENCH, local mismatch for AMS-LayoutBench and the full public suite for AIChipBench.
- [Feedback settings](data/feedback.csv) reproduce [AIChipBench Table 50](https://arxiv.org/pdf/2611.33093v1#page=62). Each row covers four agents, three tasks and 32 trials per combination. The [Table 36](https://arxiv.org/pdf/2611.33093v1#page=50) adaptation counts in `checks.csv` are a subset. Total agent-hours from [Table 38](https://arxiv.org/pdf/2611.33093v1#page=48) include failed and capped attempts. Divide by acceptances for the cost per qualifying design. The paired bootstrap interval is quoted from the study.
- [Cumulative checks](data/gates.csv) reproduce [AIChipBench Table 30](https://arxiv.org/pdf/2611.33093v1#page=41). The earlier series and the cross-architecture group have different agents and tasks. Compare each cumulative column with the final column within its own group.
- [Routing outcomes](data/routing.csv) and [overall scores](data/overall.csv) preserve [AIChipBench Tables 64 and 65](https://arxiv.org/pdf/2611.33093v1#page=76). The code counts gains and losses separately. It bounds losses among completed designs within each agent and target before summing. Overall scores are reported point estimates. Neither the percentages nor the labels are new routing measurements.
- [Deadlines](data/horizons.csv) preserve 28 pairs of rates from [Long-Horizon Analog Design Bench Figure 4](https://arxiv.org/pdf/2609.33356v2#page=8). The script reconstructs the two-hour and six-hour counts and bounds the new passes. The six panels have overlapping cohorts. A different design can be delivered at each deadline.

### Reproduce the 13-study sensitivity analysis

Run `python3 reanalyze.py --sensitivity results`. This writes four UTF-8 CSVs in the named folder. The script uses the same ranking, tie and single-task deletion rules for both sets.

- [Comparison definitions](data/panels.csv) give the exact source and endpoint pair. Join `panel` to [extracted observations](data/observations.csv) and `fulltext_id` to [screening decisions](data/fulltext.csv). The 14 index comparisons come from the tables identified during screening. Other tables and added rows are sensitivity checks. A paper is never counted twice in a leave-one-paper-out deletion.
- Each observation is one system in one nonoverlapping block of its comparison. Multiply tasks by repeats for its denominator. Status codes are 0 or 1. Percentages and fractions retain their displayed precision. Recover the sole integer within half the last displayed unit. Only the MAGE stress test in FT200 uses truncation. Reported budgets describe delivered attempts. Search cost and access to feedback vary.
- `systems.csv` gives reconstructed counts by system. `comparisons.csv` gives the leader sets, losses and retention within each comparison. Filter `view=index` before counting the 52 system rows or 14 comparisons. A blank retention means zero initial passes. Percentage-point drop divides lost passes by all attempts, while conditional attrition divides them by initial passes.
- `pairs.csv` records signed left-minus-right differences. Ties are excluded from strict flips. A certified flip has both absolute gaps greater than the number of attempts per task. Failure to certify leaves robustness unresolved. `sensitivity.csv` reports strata, exclusions, replacements and whole-paper omissions. Its medians weight comparisons equally and do not estimate a pooled effect. The two VeriRefine rows are removed together.
- FT027 uses Table 2 for the index comparison. Tables 1, 3, 4 and Appendix C are alternatives, including a repeat use of the default Toolkit arm. FT067 difficulty blocks reproduce each of 18 agent rows. FT075 uses the 12 task-level pass@1 rows per system. FT106 uses four distinct agent configurations. FT143 and FT150 are flagged for reporting and specification uncertainty. The two explicit exclusions in FT143 concern other reported cells, not a correction of the included values. The source notes in `panels.csv` document the remaining decisions.


### Reconstruct the selection outcomes

In `sensitivity.csv` use the `combined` row for six reference and fourteen index comparisons. The columns `no_selection_loss`, `tie_break_matters` and `no_common_leader` partition the comparisons by intersection of the initial and final winner sets. The column `with_loss` instead counts comparisons with fewer reported passes. Among `unique_initial` comparisons, `unique_maintained` counts initial leaders that remain optimal and `unique_retained_alone` requires a sole final winner. The three-way split is 14/5/1. Test the dependence on selection by omitting the rounded SDC means, excluding comparisons in which all systems tie initially, substituting the VeriMA contract comparison or admitting Novara. The last two changes each give 13/5/2. Scenarios containing SDC leave retention summaries and counts of certified reversals blank. There is no pooled estimate of reliability.

### Trace the sample

The [discovery ledger](data/discovery.csv) retains 338 distinct sources and their screening decisions. The column 来源 gives the discovery route and 用途 preserves the preliminary label. `bib_key` identifies the 82 sources cited in the English review. `review_role` gives their main use. A blank citation key means the work was not cited. The other 14 references are the repository, six historical works, three reports traced via Liu et al. and four further reports identified through venue searches. RTLFixer appeared in both searches and counts once.

The column `screen_decision` separates five reference studies, two additional analyses, 62 context sources, 61 outside the focus, 207 records for follow-up and one unresolved link. All 338 received a title or source check. The flag `abstract_matched` identifies 303 records with matching abstract metadata. The dated subset and the technical review overlap.

#### Full-text follow-up

Join the [207 screening decisions](data/fulltext.csv) to the discovery ledger by `fulltext_id`. The screen asks whether a language model uses external observations to decide a subsequent action and whether two or more systems or variants report cumulative outcomes on identical task sets with equal numbers of attempts. The later check must imply the first for the very same output. We accept counts and rates with a unique integer reconstruction. The 13 candidates are cited in the extension. Their initial screening labels are retained.

| Decision | Records | Interpretation |
|---|---:|---|
| A | 13 | Selected for stratified extraction. The screening note is an example. Use the extracted observations for all eligible arms. |
| B | 18 | Borderline. A stated ambiguity prevents inclusion. |
| C | 174 | Fails at least one condition for this comparison. May still inform the review. |
| W | 1 | FT001 was withdrawn at v2. We inspected v1 for context only. |
| X | 1 | FT207 has a poster abstract only. Eligibility remains unknown. |

The first three groups contain 205 reports. We checked relevant methods, results, tables and appendices. This was an agent-assisted screen with targeted rechecking, without independent human double screening or experimental reruns. `agent_feedback` indicates documented feedback (Y), none in the evaluated configuration (N), or unresolved (U). `reason_code` records the main reason. FIT denotes a candidate, AMBIG an unclear protocol, STATIC no qualifying feedback, SINGLE a missing comparator or second check, UNPAIRED different outputs or tasks, NONNESTED a noncumulative endpoint, DENOM insufficient count information and OBJECT a different unit. WITHDRAWN and POSTER are availability decisions.

`source_url` preserves the inventory record. `evidence_url` and `pdf_page` point to the version examined and its physical PDF page. FT189 has no arXiv stamp on its first page. We checked the versioned URL and title. FT197 and FT201 use indexed OpenReview full-text passages. FT198, FT200, FT204 and FT205 also use public preprints for page references. FT206 links to the author's manuscript page. FT207 links to the conference listing. `locator_zh` and `evidence_zh` give the table or section and rationale in Chinese. Arrows describe cumulative counts within a system, including checks reconstructed from result categories. These counts do not establish independent validation.

The December 2026 screen covered cs.AR, cs.AI, cs.LG, cs.SE and eess.SY through 26 December. We merged cross-listings by arXiv identifier and screened 10,757 distinct titles. The following regular expressions were combined as alternatives inside word boundaries, ignoring case. The 65 matches are marked in `dec_title_match`. Six were already in the repository.

```text
RTL | RTL-to-GDS | SystemVerilog | Verilog | EDA | chip design | analog (IC|circuit|layout|testbench)
circuits? (design|sizing|layout|generation) | hardware (design|model checking|optimization|verification)
IC (design|layout) | VLSI | testbench | tapeout | SDC | HLS | verification of RTL | SPICE | floorplanning
logic synthesis | netlists? | timing closure | FPGA design | PPA | silicon engineering
agentic hardware | design automation | integrated circuits? | full.stack silicon
```

[Chronology](data/chronology.csv) covers 231 first submissions in the repository snapshot. [Milestones](data/milestones.csv) give 26 selected examples. [First mentions](data/first_seen.csv) date the 229 README links traceable without a title correction. To rebuild just this last file, run `python3 first_seen.py /path/to/Awesome-LLM-Circuit-Agent` with the full history through [6dc44f6](https://github.com/qhy991/Awesome-LLM-Circuit-Agent/tree/6dc44f6a5fd01983b1ed0159bdac85e99dd2446e).

### Regenerate the figures

Install Matplotlib and run these commands to write PDF, SVG and PNG files in `figures/`. The framework includes an illustrative RTL trace and a measured comparator case. The design overview illustrates the digital and analog workflows. The remaining external figures use the CSV files.

```sh
python3 framework.py
python3 overview.py
python3 reanalyze.py --figure
python3 chronology.py --figure
```

Tables are typeset in the manuscript. Reconcile their entries with the command output if the inputs change.

## Submission status

Local validation used TeX Live 2026, pdfLaTeX with shell escape disabled and the [arXiv preflight parser](https://github.com/arXiv/submission-tools) at revision 565c606. The upload archive compiled after isolated extraction, with the same page text as the editable build. All font entries were embedded. The local epstopdf package reports that shell escape is disabled. All seven external figures are already PDF files, so no conversion is needed.

This is a survey. The [arXiv CS moderation notice](https://blog.arxiv.org/2025/10/31/attention-authors-updated-practice-for-review-articles-and-position-papers-in-arxiv-cs-category/) calls for acceptance by a peer-reviewed conference or journal and documentation of successful review. The source archive contains no acceptance documentation. The [arXiv TeX instructions](https://info.arxiv.org/help/submit_tex.html), [metadata guidance](https://info.arxiv.org/help/prep.html) and [generative AI guidance](https://info.arxiv.org/help/moderation/index.html) cover separate aspects of submission. No live submission has been made.
