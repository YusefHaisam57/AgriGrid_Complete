# AgriGrid browser dashboard

This is a static web application. From the project root, run:

```bash
python -m http.server 8000 --directory web
```

Open `http://127.0.0.1:8000`. The site loads `pivots.json`, `agents.json`, and `results.json` via `fetch`, so serve it over HTTP rather than opening `index.html` directly from the file system.

`agents.json` contains the selected live policies (Q-learning design A seed 2, Dueling-DQN seed 3, REINFORCE extendedF seed 0). `results.json` contains validation-only metrics for all 17 merged controller variants. Rebuild the two generated files from the project root with `python scripts/build_site_bundle.py` after intentionally changing the frozen checkpoints or validation inputs.

No backend server, API key, or Node.js installation is required to run the dashboard. Internet connectivity is only needed for optional third-party font resources; the core app and project data are served locally.
