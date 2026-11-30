# Deployment guide

Three clouds, in this order (each later step needs a value from the earlier one).

## 1. Supabase (database)

1. https://supabase.com → New project (free tier). Note the **project ref**
   (the subdomain of your project URL).
2. SQL Editor → paste the contents of `db/migrations/001_init.sql` → Run.
   (Or: `supabase link --project-ref <ref>` then `supabase db push`.)
3. Project Settings → API: copy the **URL**, **anon key**, and
   **service_role key**.
4. Seed the default dataset:
   ```bash
   SUPABASE_URL=https://<ref>.supabase.co \
   SUPABASE_SERVICE_ROLE_KEY=<service-role-key> \
   python db/seed.py
   ```

## 2. GitHub

```bash
gh auth login
gh repo create ait204-three-cloud --public --source . --push
```

## 3. Render (FastAPI model tier)

1. https://render.com → New → Blueprint → pick the GitHub repo
   (`render.yaml` configures everything).
2. When prompted for env vars, set `SUPABASE_URL` and
   `SUPABASE_SERVICE_ROLE_KEY`.
3. After deploy, verify: `https://<service>.onrender.com/healthz` returns 200
   and `/version` shows the git SHA, PyTorch version, and project ref.

## 4. Streamlit Community Cloud (UI tier)

1. https://share.streamlit.io → New app → repo `ait204-three-cloud`,
   main file `ui/app.py`.
2. App settings → Secrets → paste (values from steps 1 and 3):
   ```toml
   API_URL = "https://<service>.onrender.com"
   SUPABASE_URL = "https://<ref>.supabase.co"
   SUPABASE_ANON_KEY = "<anon-key>"
   ```

## 5. Finish the README

Fill the five lines at the top of `README.md` (section number, Streamlit URL,
Render URL, Supabase project ref), retake the two screenshots in
`docs/screenshots/` from the deployed Streamlit app if your instructor wants
deployed-URL screenshots, commit, and push.
