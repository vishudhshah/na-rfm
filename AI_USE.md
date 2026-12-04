# AI Use

This file documents how AI tools were used in the DSC 180A Q1 capstone (code, experiments, report and README).
The AI used was [Hermes Agent](https://github.com/NousResearch/hermes-agent) as the harness, with the model GLM 5.3 Flash.

## Summary

AI was used as an assistant for understanding, debugging, running and monitoring the replication, and for writing polish.
All experimental design, result interpretation and final decisions were mine, and every result in the report was checked by me.

## AI-assisted tasks

### 1. Understanding the NA-RFM paper and codebase

I used AI to help me read Wang, Belkin and Wang (2026) and the paper's code: the two Gaussian denoisers behind noise alignment, the RFM direction fitting, the guidance hooks, and how the launchers, samplers and evaluation scripts fit together.

### 2. Adapting the code and debugging

I used AI as a coding assistant while writing the replication driver scripts on top of the paper's codebase, for example for the offline PCA and RFM parts, the five sampling rows and the FID evaluation.
It also found and fixed two bugs in the template scripts: a file-glob that loaded PNG grids as samples, and a summary writer that read accuracies from the wrong schema.
I reviewed every suggestion before using it.

### 3. Running and monitoring the replication on DSMLP

I ran the starter notebook myself.
For the replication driver, which runs for hours on a shared GPU cluster, I set up an AI agent to launch it, watch its logs, and recover the run when DSMLP preempted the pod mid-run.
It rebuilt the run on a new pod from the saved outputs without losing completed work.
I reviewed the logs, metrics files and sample grids myself before using any result.

### 4. Report language and structure

I wrote a first draft of every report section and then used AI to refine the language and structure of those drafts.

### 5. README

I used AI to help keep `README.md` up to date as the experiments changed, for example the table that maps each report item to the command that makes it.

### 6. Checking result interpretations

I wrote my own rough interpretations of each result and figure first.
I then used AI to cross-check whether my reading was broadly correct, and I made the final call on every claim in the report.

## Representative prompts

- "Explain how noise alignment corrects the noise statistics at high noise levels, and where this happens in the code."
- "Walk me through how the RFM direction is fit from block activations and turned into a guidance vector."
- "The driver crashes with `_pickle.UnpicklingError` on a PNG file. RCA and smallest fix?"
- "Watch the DSMLP run; if the pod is preempted, rebuild it on a new pod and resume without losing completed work."
- "Here is my draft of this section. Tighten the language and structure without changing the claims."
- "Build this report table from the saved result files, not from numbers typed by hand."

## Human contributions (no AI)

- The direction for the Q1 capstone, chosen with our mentor.
- The experimental choices: which settings to replicate, the extra λ values in the sweep, and the 2,048-image NA-RFM row.
- Running the starter notebook myself.
- The first draft of every report section, and the first interpretation of every result.
- Most of the LaTeX writing and formatting, done locally and not on Overleaf.

## Testing and validation

- I checked the logs, metrics files and sample images for every run myself before using any result.
- I compared the reported numbers in the tables and text against the saved output files.
- I sanity-checked results against known behavior: near-chance accuracy without guidance, NA-only rows matching the paper's values, and the driver resuming correctly after the preemption.
- I checked the bibliography entries against arXiv and the published proceedings.
