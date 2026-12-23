# Running the browser demo

Use `compose.web.yaml` with the base Compose file for a local launch. The optional file adds Streamlit and leaves the default training and CI services alone. If you have already prepared the original recordings and model, skip the preparation commands.

```bash
docker compose build api
docker compose run --rm prepare
docker compose -f compose.yaml -f compose.web.yaml up -d --build --wait api grafana web
```

Open [WellMonitor](http://127.0.0.1:8501/) on the Docker host. The web container contacts FastAPI at `http://api:8000`. Only the server operator can change that address through `WELLMONITOR_API_URL`. The browser never needs to contact FastAPI.

## Four minutes for the defense

**0:00–0:45 · Explain the split.** Introduce the goal of detecting developing well faults. Start with the original benchmark of 142 real recordings, six input channels, ten classes and separate training, validation and test wells. The model uses only readings available by the end of each window.

**0:45–1:45 · Run a real recording.** Open Replay, choose `WELL-00010_20171218180131` and select **Start new replay**. The star marks a case selected after evaluation. Preview uses synthetic signals. Show the pressure or temperature trace, score and alarm threshold. Each run creates a distinct stream.

**1:45–2:45 · Explain one decision.** Inspect the incident at 20:40:50 UTC on 18 December 2017. In the reference benchmark the score reached 0.7591 against 0.4275. The alarm was 50 seconds after the labeled transition began and 35 minutes 10 seconds before the established phase. Show the T-TPT contribution and the missing choke reading. Contributions explain why the model favored the valve closure class. A field engineer would still have to check the physical cause.

**2:45–3:30 · Show the full results.** Follow **Open this replay in Grafana** to demonstrate persistence, then open **Model performance**. Show how one successful alert differs from performance over all held-out wells. For the reference demo, only 13 of 27 events were detected and six were typed correctly. Explain that CatBoost was selected on validation before testing. The strongest test macro-F1 alone cannot determine the deployed winner.

**3:30–4:00 · Show a miss.** Use `WELL-00004_20171031171509` as a quick restriction example with no valid new alarm during the labeled fault. Explain the shortage of independent wells, missing sensors and the need for further validation. Save screenshots of one success, one miss and the comparison page before the exam.

## Deployment settings and verification

The public reverse proxy must supply HTTPS, access control, `/grafana/` and `/logout` before configuring `WELLMONITOR_PUBLIC_BASE` to its origin. That variable controls links only. It does not add authentication. The local setup defaults to Grafana on loopback port 3000 and omits the sign-out link. Keep any server-specific configuration and credentials outside Git. Use the hosted deployment's existing Compose override on the VM instead of stacking two definitions of the web service.

To check the page against the saved model, run the following after the local services are ready. The check simulates API health replies with both matching and mismatched model identifiers. It never submits a recording.

```bash
docker compose -f compose.yaml -f compose.web.yaml run --rm --no-deps -v "$PWD/tests:/app/tests:ro" web env PYTHONPATH=/app python tests/check_web.py
```
