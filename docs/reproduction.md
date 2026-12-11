# Reproducing the experiments

Run the commands from the repository root. Reading the paper and reconstructing Table 2 require no model downloads. The full inference runs use Python 3.11, Windows x64, and CUDA. The supplied uv lock targets this environment.

## Check the published results

Run `python scripts/verify_challenge_table.py` to reconstruct the nine model-and-prompt rows of Table 2 from [confusion.csv](../results/tables/confusion.csv) and [behavior.csv](../results/tables/behavior.csv). The three score columns are macro-F1 for each visible history length. The last two columns count directional cue edits and changes under a bystander rename.

| Paper result | Aggregate evidence |
| --- | --- |
| Fictional challenge under six answer mappings | [Per-model movement and stability counts](../results/tables/answer_mappings.json) |
| Table 3, CAD | [Original balanced accuracy and paired changes](../results/tables/cad-context.csv), [reversed-letter results](../results/tables/cad-answer-order.csv) |
| CAD ranking and baseline comparisons | [Paired AUROC and balanced-accuracy contrasts](../results/tables/cad-paired-comparisons.csv) |
| CAD unrelated-parent control | [Matched parent replacements and intervals](../results/tables/cad-parent-control.json) |
| Figure 1 | The `paired_delta` rows for balanced accuracy in the [CAD](../results/tables/cad-context.csv) and [CSC](../results/tables/csc-intent.csv) tables. Multiply differences by 100 for percentage points. |
| Published human judgments | [CAD and CSC label counts](../results/tables/human-labels.json) |

## Set up the inference environment

In Windows Command Prompt with uv installed, run

```bat
uv sync --frozen --extra local
.venv\Scripts\activate.bat
python -m unittest discover -s tests -q
python -m banter_eval.cli fetch-model tinyllama
python -m banter_eval.cli fetch-model phi3
```

The reported runs use local inference. The exact weights are recorded in the [model registry](../banter_eval/models.json). Downloading weights and public corpora requires internet access.

## Fictional challenge

The [scenario families](../banter_eval/families.psv) supply the authored exchanges. The generator creates the train, development, and test splits. Table 2 uses the 120 development cases.

```sh
python -m banter_eval.cli build
python -m banter_eval.cli run --config configs/dev.json
python -m banter_eval.cli evaluate --config configs/dev.json
python -m banter_eval.challenge_order --dev-run results/runs/development-0055dba8faa0
```

Use the directory printed by the run command if its identifier differs. The answer-order experiment reuses the original logits and evaluates the other five mappings on the full-history, cue-aware development panel.

## Public human-reference experiments

Fetch CAD and ConvAbuse, then run the context comparison and the CSC friendly-intent experiment. The CSC command fetches its source. The CAD run also computes ConvAbuse rater agreement.

```sh
python -m banter_eval.cli fetch cad
python -m banter_eval.cli fetch convabuse
python -m banter_eval.public_context
python -m banter_eval.friendly_intent --fetch
python -m scripts.verify_public_evidence --cad results/native/public-human-context/4c145cf95a3a --csc results/native/csc-friendly-intent/b99dd4cfecf5
python -m banter_eval.human_labels
```

The verification command checks the saved predictions and writes the summary used by the controls below. Commands show the published run identifiers. Substitute the directories printed by your run if they differ.

```sh
python -m banter_eval.submission_controls
python -m scripts.verify_submission_controls results/native/cad-controls/86b4a010d5b5
python -m scripts.verify_cad_ranking results/native/cad-controls/86b4a010d5b5
python -m banter_eval.parent_control
python -m scripts.verify_parent_control results/native/cad-parent-control/ef0237bd1034
```

The first control fits a target-only TF-IDF baseline and repeats the CAD comparisons with exchanged answer letters. The ranking check averages the abuse-minus-other logit margin across both assignments before computing AUROC. The parent control compares the real parent with matched unrelated parents for basic-prompt Phi-3.

Dataset citations, access details, and checksums appear in the [CAD and ConvAbuse source registry](../banter_eval/sources.json) and the [CSC loader](../banter_eval/friendly_intent.py). The original releases are [CAD v1.1](https://doi.org/10.5281/zenodo.4881008), [ConvAbuse](https://github.com/amandacurry/convabuse), and [CSC Part 1](https://github.com/CoPsyN/CSC).

## Build the paper

With Tectonic installed, run the following command to write the PDF to the repository root.

```sh
tectonic --outdir . paper/llm_banter_vs_harassment_report_paper.tex
```
