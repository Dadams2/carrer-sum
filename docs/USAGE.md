# Usage

Input file

Add one researcher name per line in `names.txt`.

Example:

```text
Giuseppe Barca
Carole Pateman
```

Run

```bash
python main.py --max_papers 20
```

Options

- `--max_papers`: maximum number of publications fetched per researcher.

Outputs

- Reports: `reports/<researcher>_career_report.md`
- Papers and vector store: `papers/<researcher>/`

Operational notes

- Google Scholar availability and rate limits can affect results.
- Some publication URLs are not direct PDFs and are skipped.
- Report quality depends on source quality and local model behavior.
