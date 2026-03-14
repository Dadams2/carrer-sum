# Troubleshooting

No publications found

- Confirm the name spelling in `names.txt`.
- Try a smaller `--max_papers` value.
- Re-run later in case of temporary source issues.

PDF download failures

- Many publication pages are not direct PDF files.
- Network or remote host restrictions may block downloads.

Model or Ollama errors

- Ensure Ollama is running.
- Ensure the model exists locally:

```bash
ollama pull mistral
```

Dependency installation fails

- Upgrade pip:

```bash
python -m pip install --upgrade pip
```

- Use a clean virtual environment and reinstall dependencies.
