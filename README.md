# Friendly Banter or Online Harassment?

**[Read the research paper (PDF)](llm_banter_vs_harassment_report_paper.pdf)**  
*Evaluating Contextual Understanding in Large Language Models* · Khanh Van, 2026

Can a model recognize when the same remark goes from welcome teasing to harassment? This study evaluates TinyLlama-1.1B-Chat and Phi-3-mini-4k-instruct by holding a remark fixed and changing the conversation around it.

| Experiment | What the comparison showed |
| --- | --- |
| Fictional conversations | With the full history and a cue-aware prompt, Phi-3 moved toward the expected label on 4 of 25 cue edits. None of those successes held across all six answer-letter assignments. |
| Contextual Abuse Dataset (CAD) | On 248 expert-labeled Reddit replies, adding the parent lowered basic-prompt Phi-3 balanced accuracy from 71.8% to 58.9%. |
| Conversational Sarcasm Corpus (CSC) | On 384 responses, the estimated change in balanced accuracy for speaker-reported friendly mockery was −1.4 percentage points for TinyLlama and +3.7 for Phi-3. Both 95% intervals included zero. |

The fictional cases use the author’s expected readings. CAD provides expert judgments of person-directed abuse, while CSC records speakers’ intentions and observers’ interpretations. None of the three measures whether the actual recipient welcomed a remark.

## Reproduce a result

From the repository root, run the following command with Python 3.11 to reconstruct Table 2 from the published counts. It uses the standard library and runs offline.

```sh
python scripts/verify_challenge_table.py
```

The [reproduction guide](docs/reproduction.md) covers the model runs, statistical checks, and paper build.

## Repository contents

| Directory | Contents |
| --- | --- |
| [banter_eval/](banter_eval/) | Authored challenge scenarios, dataset construction, prompts, inference, and analysis |
| [configs/](configs/) | Study design and experiment configurations |
| [results/tables/](results/tables/) | Aggregate counts, paired comparisons, and robustness checks reported in the paper |
| [paper/](paper/) | LaTeX manuscript, references, and the context-effects figure |
| [scripts/](scripts/) | Checks for the reported results and generated experiment outputs |
| [tests/](tests/) | Tests for dataset construction, experiment execution, and statistical methods |
