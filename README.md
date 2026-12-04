# tigerai-batch

Run TigerAI ICES assessments for your own target–indication pairs with your own OpenAI API key, through the
OpenAI Batch API.

TigerAI scores the causal genetic evidence that a target (gene) is relevant to an indication (disease) with
GPT-5 and a structured evidence protocol (ICES). The web service at <https://tigerai.bio/> returns released
assessments immediately and runs a limited number of new queries per day. This pipeline is for larger sets,
such as one disease against all protein-coding genes.

- **Same request as the paper.** Each request is the one used for the GPT-5 assessments in the TigerAI paper:
  the same developer prompt and JSON schema, model snapshot `gpt-5-2025-08-07`, reasoning effort `high` and
  no tools. The test suite checks this against requests captured from the paper's query script.
- **Released pairs are skipped.** The 19,841 pairs already assessed for the paper (13,022 benchmark and
  6,819 post-cutoff pairs) are marked in the plan and are not queried again unless you ask.
- **Cost is estimated before anything is sent**, and a required spend limit stops submission.

## Install

Python 3.9 or later.

```bash
git clone https://github.com/gcb-hub/tigerai-batch.git
cd tigerai-batch
pip install .            # or: pip install -r requirements.txt, then use python -m tigerai_batch
export OPENAI_API_KEY=sk-...   # read from this variable; never written to disk
```

## Use

```bash
tigerai-batch plan     --disease "IgA nephropathy" --out runs/igan     # 1 disease x 20,097 protein-coding genes
tigerai-batch plan     --gene TNFSF13 --out runs/tnfsf13               # 1 gene x 6,062 MeSH-mapped diseases
tigerai-batch plan     --pairs my_pairs.tsv --out runs/mine            # TSV with columns: gene, indication
tigerai-batch estimate --out runs/igan [--count-tokens 20]
tigerai-batch run      --out runs/igan --max-usd 1500 [--dry-run]       # shows the estimate, asks before submitting
tigerai-batch status   --out runs/igan
tigerai-batch export   --out runs/igan                                  # -> results.tsv
tigerai-batch verify   --out runs/igan [--citations]                    # -> verification.tsv
```

`python -m tigerai_batch ...` works the same way without installing.

### Inputs

Targets and indications are those accepted by tigerai.bio (Open Targets Platform). An indication can be given
as a name or synonym, a MeSH ID or an Open Targets ID; an ambiguous name lists the candidates.

- `--disease` uses the 20,097 protein-coding genes by default. `--targets all` uses all 77,112 targets, and
  `--genes-file` restricts to a list.
- `--gene` uses the 6,062 disease terms mapped to MeSH by default. `--indications disease` gives 18,160
  disease terms and `--indications all` gives 46,666 terms, including measurements and phenotypes.
  `--indications-file` restricts to a list.
- Pairs already released with the paper are marked `precomputed:*` in `plan.tsv` and skipped unless you pass
  `--include-precomputed` to `run`.

### Cost

The estimate uses the mean token use of the paper's request (3,343 input and 12,785 output tokens per query,
reasoning effort high). The default prices are $1.25 and $10 per 1M input and output tokens with a Batch
factor of 0.5, about **$0.066 per query**. At these prices:

| Run | Queries | Estimated cost |
|---|---|---|
| 28 targets for one disease | 28 | ~$1.85 |
| one gene × all MeSH-mapped diseases | 6,062 | ~$400 |
| one disease × all protein-coding genes | 20,097 | ~$1,330 |

Check OpenAI's current prices and override them with `--usd-per-m-input`, `--usd-per-m-output` and
`--batch-discount`. Output tokens vary between queries, so the actual cost can differ from the estimate.
`--count-tokens N` counts exact input tokens for N sampled requests with OpenAI's free token-count endpoint.
`--max-usd` is required: spend is tracked from the token usage the API returns, and nothing new is submitted
if the projected total would exceed it.

### Runs

- All state is in `<out>/state.json`, so a run can be stopped and restarted (`run` again resumes).
- Failed or unparseable requests are retried for up to 3 rounds (`--max-rounds`).
- Batches rejected for the account's queue limits are resubmitted without counting as a round.
- Requests are split into Batch files of at most 2,000 requests (`--chunk`, up to 10,000; files stay under
  the 200 MB Batch limit).
- Model and reasoning effort are fixed for each run directory. `--model` and `--effort` allow other settings,
  with a warning; only the default setting was evaluated in the paper.
- `--no-store` asks OpenAI not to store the responses.

### Outputs

- `raw/<GENE>-<INDICATION>.json`: the full API response with request metadata, in the same
  `{"metadata", "response"}` format as the released TigerAI assessments.
- `results.tsv`: verdict, ICES and the four sub-scores (HGC, BIO_COH, FUNC_ANIMAL, CONSISTENCY), `supported`
  (ICES ≥ 4, that is Strong or Very Strong), number of citations, model, token use and the integration summary.
- `verification.tsv`: the free checks below.

### Checks

`verify` runs checks that need no model calls:

- internal consistency: the verdict matches the ICES band, scores are within 0–6, the answer names the
  queried target, every evidence item carries a citation, and the evidence register is not empty;
- with `--citations`: whether each cited PMID exists (NCBI E-utilities) and each DOI resolves (doi.org).

A missing identifier flags the citation for checking. It does not by itself mean the claim is false: language
models often cite the right finding with a wrong identifier.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests make no API calls. They check that requests equal the paper's request, the reference data and name
resolution, the full Batch lifecycle against a fake client that replays stored GPT-5 responses (including a
failed request and a queue-limit rejection), the dry run and the spend limit.

## Data

`tigerai_batch/data/` holds the reference data used at run time:

- `ices_template.json`: the paper's request, with placeholders for the target and the indication;
- `targets.tsv.gz`, `indications.tsv.gz`: targets and indications accepted by tigerai.bio, from the
  [Open Targets Platform](https://platform.opentargets.org/) (CC0 1.0), with MeSH names from the
  U.S. National Library of Medicine;
- `precomputed.tsv.gz`: the 19,841 target–indication pairs released with the paper.

## Citation

TigerAI: An AI-powered genetic evidence platform to support clinical development.
bioRxiv (2026). <https://doi.org/10.64898/2026.08.29.748046>

Paper code and data: <https://github.com/gcb-hub/TigerAI>

## License

MIT (see `LICENSE`).
