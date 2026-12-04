# tigerai-batch

Score your own target–indication pairs with TigerAI, using your own OpenAI API key and the OpenAI Batch API.

TigerAI rates the causal human genetic evidence that a target (gene) is relevant to an indication (disease),
using GPT-5 and a structured evidence protocol (ICES). Each request is the one used for the GPT-5 assessments in
the TigerAI paper: the same prompt and output schema, model snapshot `gpt-5-2025-08-07`, reasoning effort `high`
and no tools. For a few pairs, or for pairs already assessed in the paper, use the web service at
<https://tigerai.bio/>.

## Install

Python 3.9 or later.

```bash
git clone https://github.com/gcb-hub/tigerai-batch.git
cd tigerai-batch
pip install .
export OPENAI_API_KEY=sk-...
```

## Use

1. Write your pairs to a TSV (or CSV) file with the columns `target` and `indication`:

   ```
   target	indication
   TNFSF13	IgA nephropathy
   CFH	IgA nephropathy
   PCSK9	Hypercholesterolemia
   ```

   Use approved gene symbols and disease names. Both are inserted into the prompt as written.

2. Check the cost (nothing is sent):

   ```bash
   tigerai-batch estimate pairs.tsv
   ```

3. Run:

   ```bash
   tigerai-batch run pairs.tsv --out runs/mine --max-usd 20
   ```

   This shows the estimate, asks for confirmation, submits the requests, waits for the Batch API (usually
   minutes to hours, at most 24 hours) and writes the results. If it is interrupted, run
   `tigerai-batch run --out runs/mine --max-usd 20` to resume. `tigerai-batch status --out runs/mine` checks a
   run once. A failed request is resubmitted, up to three attempts in total.

## Output

In the run directory:

- `results.tsv`: one row per pair with the verdict (Very Strong, Strong, Moderate, Weak or Insufficient), ICES,
  the four sub-scores (HGC, BIO_COH, FUNC_ANIMAL, CONSISTENCY), `supported` (ICES ≥ 4, that is Strong or Very
  Strong), token use and the model's integration summary.
- `raw/`: the full response for each pair, including the evidence items and the citations behind each score.

The citations are the model's own and are not checked by this tool. Language models often cite the right
finding with a wrong identifier, so check a citation before relying on it.

## Cost

At the default prices ($1.25 and $10 per 1M input and output tokens, with the 50% Batch discount) a pair costs
about **$0.066** (on average 3,343 input and 12,785 output tokens). For example, 1,000 pairs cost about $66, and
one disease against all 20,097 protein-coding genes about $1,330. Output length varies, so the actual cost can
differ. If OpenAI's prices change, pass `--usd-per-m-input`, `--usd-per-m-output` and `--batch-discount`.

`--max-usd` is required. Spend is tracked from the token use the API reports, and nothing new is submitted once
the projected total would exceed the limit. `--dry-run` writes the request files without sending anything.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests make no API calls. They check that the request equals the paper's request and run the whole Batch
cycle against a fake client that replays stored GPT-5 responses.

## Citation

TigerAI: An AI-powered genetic evidence platform to support clinical development.
bioRxiv (2026). <https://doi.org/10.64898/2026.08.29.748046>

Paper code and data: <https://github.com/gcb-hub/TigerAI>

## License

MIT (see `LICENSE`).
