# Build the write-up Space

From the repository root, install the build dependencies and render the report.

```bash
python -m pip install -r competition/space/requirements.txt
python competition/space/build.py ../inkling-lookup-space
```

Serve the output over HTTP so the explorer can load its data.

```bash
python -m http.server 8000 --bind 0.0.0.0 --directory ../inkling-lookup-space
```

Open port 8000 in your browser. Upload the output directory's
contents to the root of a public Hugging Face Static Space. The package contains
HTML, CSS, MathML, figures, and a browser-side results explorer. Code links point to the planned
public `work` branch of `TurboFreeze/halo`.

Regenerate the explorer data from the recorded prediction files when needed.

```bash
python competition/space/export_results.py ../baseline-results > competition/space/results.json
```
