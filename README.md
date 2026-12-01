# Three-Cloud Linear Regression Lab (CST-435)

**Name:** Mohamed Mohamady
**Section:** CST-435, Search Engines and Data Mining Lecture & Lab
**Streamlit Cloud URL:** https://ait204-three-cloud-lunfxvzfneyhxvyarrdzps.streamlit.app
**API URL (FastAPI tier):** https://api-production-53897ffc.up.railway.app
**Hosting note:** The FastAPI service runs on Railway instead of Render.com. My new Render account was auto-suspended at signup ("suspicious activity") before any deploy; a support appeal is filed. Railway fills the same role in the architecture: a managed cloud host serving the model API over HTTPS. The repo still includes a ready `render.yaml`, so the service deploys to Render unchanged once the account is restored.
**Supabase project ref:** `tdcotsqayownmubtcabg`
**Migration files:** [`db/migrations/001_init.sql`](db/migrations/001_init.sql)

An interactive demo that trains a PyTorch linear regression in real time and
saves every run for comparison. Streamlit Community Cloud serves the UI,
a FastAPI service hosts the model, and Supabase Postgres holds the synthetic
dataset parameters, the run history, and the prediction log. The Streamlit
process contains no model code and no SQL: every training job and prediction
goes over HTTPS to the API, and the Run History tab reads Supabase through
the read-only anon key.

## Architecture

```
Streamlit Cloud (ui/app.py)
   │  HTTPS: /datasets /train /predict /runs /runs/{id}
   ▼
FastAPI on Render (api/main.py, api/training.py, api/db.py)
   │  service-role key (read datasets, write runs + predictions)
   ▼
Supabase Postgres (db/migrations/001_init.sql: datasets, runs, predictions)
   ▲
   └─ Streamlit "Run History" tab: anon key, SELECT only (RLS)
```

## Repository layout

| Path | Purpose |
|---|---|
| `db/migrations/001_init.sql` | Creates `datasets`, `runs`, `predictions` + RLS policies |
| `db/seed.py` | Seeds the default dataset (idempotent) |
| `shared/generator.py` | Deterministic synthetic data generator (both tiers import it) |
| `shared/schemas.py` | All Pydantic request/response models |
| `api/main.py` | FastAPI endpoints (`/datasets`, `/train`, `/predict`, `/runs`, `/runs/{id}`, `/healthz`, `/version`) |
| `api/training.py` | PyTorch mini-batch SGD training loop |
| `api/db.py` | Supabase persistence helpers (service-role key) |
| `ui/app.py` | Streamlit app: Concepts, Train, Predict, Run History, Model Card |
| `tests/` | Pytest suite (schemas, healthz, numerics, Supabase round-trip) |
| `model_card.md` | Model card rendered in the UI |

## Run locally

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
# point at Supabase (hosted project, or `supabase start` for the local stack)
export SUPABASE_URL=... SUPABASE_SERVICE_ROLE_KEY=...
psql "$SUPABASE_DB_URL" -f db/migrations/001_init.sql   # or: supabase db push
python db/seed.py
uvicorn api.main:app --reload --port 8000
# second terminal:
export API_URL=http://localhost:8000 SUPABASE_ANON_KEY=...
streamlit run ui/app.py
pytest    # round-trip test runs when SUPABASE_* env vars are set
```

---

## Engineering Report

### Decision justifications

**Learning rate.** The default learning rate is 0.01. On this dataset, x
spans [-10, 10], so x² terms in the MSE gradient can reach 100; SGD on a
quadratic bowl is stable only while the step size stays below roughly
2/λmax of the input covariance, which puts the stability ceiling for this
data near lr ≈ 0.06. At 0.01 the loss falls to the noise floor (σ² = 4)
within a handful of epochs and settles there: fast enough to feel live in
the browser, with a comfortable safety margin. The two screenshots below
show the contrast the client asked to see: `lr = 0.01` converging (test
MSE 4.86, MAE 1.75, R² 0.976 on the default dataset) and `lr = 0.08`,
just past the stability bound, where the loss overflows past 10¹² and the
run is halted and recorded as diverged.

![Converging run, lr=0.01](docs/screenshots/train_converged.png)
![Diverging run, lr=0.08](docs/screenshots/train_diverged.png)

**Stopping criterion.** Training runs for a fixed, user-chosen number of
epochs (default 100) plus a divergence guard: if the mean epoch loss stops
being finite or exceeds 10¹², training halts immediately and the run is
stored with status `diverged`. I chose fixed epochs over early stopping
deliberately. This is a teaching tool: the client wants to *watch*
optimization behave under different settings, and an early-stopping
callback would hide exactly the pathologies (slow crawl at tiny learning
rates, oscillation near the stability limit) the demo exists to show. The
divergence guard is still essential: without it a diverged run would burn
the full epoch budget producing infinities, and `inf`/`NaN` values cannot
even be stored in a JSON column.

**Validation split.** Metrics come from a held-out 20% test split, shuffled
deterministically by the dataset's stored seed before training ever sees
the data. Twenty percent of 500 points leaves 100 test points, enough for
stable MSE/MAE/R² estimates on a two-parameter model, while keeping 400
points for training. Because the split is seeded, two runs on the same
dataset are scored on the *identical* test set, so differences in the run
history reflect hyperparameters, not sampling luck. All three metrics are
computed in the FastAPI tier and persisted to the `runs` table; Streamlit
only displays stored values.

**Run history and comparison.** Every run, converged, diverged, or failed,
lands in the `runs` table with its hyperparameters, metrics, and status.
The Run History tab queries that table with the read-only anon key and
renders a sortable grid, so the client can sort by `lr` and watch R²
collapse past the stability threshold, or sort by `mse` to find the best
configuration, without re-running anything. The comparisons above took
seconds precisely because both runs were already rows in the same table.

### Worldview reflection

A regression model is a claim about the world, and the data scientist is
the only person in the room who knows how fragile that claim is. A
non-technical client will read "R² = 0.98" as "the model is right."
Honesty, in the sense of Proverbs 11:1 ("a false balance is an
abomination to the Lord, but a just weight is his delight") requires me
to say what the number actually means: the model is right *on data like
the data it saw*, straight-line data with well-behaved noise, inside the
range it sampled. It says nothing about curved relationships, shifted
conditions, or inputs outside [-10, 10]. Stewardship extends the same
duty to the client's resources and decisions: they will act on this model,
and concealing its limits transfers risk onto someone who cannot see it.
That is why the model card ships inside the app itself rather than in a
document nobody opens, and why diverged runs stay visible in the history
instead of being deleted. Presenting failures alongside successes is not
bad marketing; it is the just weight.

*(Report word count: ~610)*

## Tests

```bash
pytest tests/ -v
```

- `test_schemas.py`: request-schema validation for `/predict`
- `test_healthz.py`: smoke test for `/healthz` (Supabase ping mocked)
- `test_training.py`: trained slope recovers the synthetic ground truth within tolerance; high-lr run diverges
- `test_supabase_roundtrip.py`: inserts a fixture dataset, trains against it, confirms the run row was written (requires `SUPABASE_URL` + `SUPABASE_SERVICE_ROLE_KEY`)
