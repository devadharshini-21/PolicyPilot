# Portfolio Screenshot & Demo GIF Checklist

Start Qdrant, FastAPI (`uvicorn policypilot.api:app --port 8000`), and Streamlit (`streamlit run app/streamlit_app.py`), wait for **System Health** to show models **WARM**, then capture these screenshots into `docs/`:

1. **`docs/screenshot_workspace.png`** — **AI Support Workspace**
   - Click **"Cracked screen on delivery"** (or **"Defective after 20 days"**) in `Hybrid + Cross-Encoder Rerank` mode.
   - Expand **Evidence & Retrieved Policy Sources** so the grounded badge, stage-latency pills, citation chips, and teal-highlighted key sentence are all visible.

2. **`docs/screenshot_experiment_lab.png`** — **Retrieval Experiment Lab**
   - Select `Q022` or `Q010` (or `Q001` to show an honest regression discussion) and click **Run 3-Way Experiment**.
   - Capture the 3 side-by-side columns with rank-change deltas (`+...↑`), stage-latency breakdown table, and 58-query aggregate comparison.

3. **`docs/screenshot_trust_center.png`** — **Evaluation & Trust Center**
   - Capture the top KPI cards (`Recall@5`, `MRR`, `Faithfulness`, `Answer Correctness`, `Human vs Judge Agreement`, `Cohen's κ`), the 3-version bar chart, and `16/16` Safety Suite table.

4. **`docs/screenshot_system_health.png`** — **System Health**
   - Capture live FastAPI status, Qdrant `104 / 104 sections`, model warmup state (`WARM`), and recent request telemetry.

5. **`docs/demo.gif`** — **15–20 second LinkedIn Demo GIF** (e.g. via ScreenToGif)
   - Show **AI Support Workspace** streaming an answer + expanding evidence → switch to **Retrieval Experiment Lab** → switch to **Evaluation & Trust Center**.
