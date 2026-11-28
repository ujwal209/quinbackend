

## Study retrieval

Set GROQ_API_KEYS and TAVILY_API_KEYS to comma-separated provider keys for generation and web research. Each service also accepts its corresponding singular environment variable. Shared provider quotas can still limit requests.

Set `VOYAGE_API_KEY` or comma-separated `VOYAGE_API_KEYS` for PDF indexing and document search. Quin tries the compatible 1024-dimensional Voyage 4 Lite, Voyage 4, and Voyage 4 Large models in that order, skipping model/key pairs that are cooling down. Upload PDFs with selectable text. Scanned pages without a text layer are skipped.

The backend uses the `quin_vector_index` Atlas index. For existing chunks that have only Gemini vectors, run `uv run python -m app.services.reindex_embeddings` from the backend directory to add Voyage vectors. The backfill can be rerun and preserves existing vectors. Verify that the Atlas index is queryable after migration.
## Deploy on Vercel Hobby

1. Set the project's root to this backend directory and use the FastAPI preset. The app entry point is `app/main.py`. Keep Fluid Compute enabled. This project sets a 300-second function maximum and deploys to Mumbai (`bom1`). Use a region close to your MongoDB cluster if it lives elsewhere.
2. Set `MONGODB_URI`, `DB_NAME` if using a different database, `JWT_SECRET`, `GROQ_API_KEYS`, and `VOYAGE_API_KEYS` in the Vercel dashboard. Keep your existing JWT secret if you want current sessions to remain valid. Use `TAVILY_API_KEYS` for web research. Image transcription uses the Groq key pool unless you set `GROQ_VISION_API_KEYS` separately.
3. Configure email with `RESEND_API_KEY` and `EMAIL_FROM` for HTTPS delivery, or `EMAIL` and `APP_PASSWORD` for Gmail SMTP. Use a verified sender for Resend.
4. From the backend directory, run `uv sync --locked`, then `uv run --locked python -m app.setup_database` against the deployment database. Wait for Atlas to show that `quin_vector_index` is queryable. Production requests skip index creation at startup.
5. Deploy from this backend directory. Check `/api/health`, a small upload, a Study Tools request, and chat streaming. Point Expo at `EXPO_PUBLIC_QUIN_API_URL=https://YOUR-PROJECT.vercel.app/api`. For a custom Vercel domain, also set `EXPO_PUBLIC_VERCEL_UPLOADS=1` in the frontend.

Vercel's 4.5 MB function payload limit applies to each entire request. Quin targets 4 MB including multipart overhead. Library sends multiple selected images one at a time. AI Packs can use already indexed Library PDFs to keep the create request small. Larger direct uploads and legacy original downloads over the Vercel payload limit need external object storage or a different host. Local deployments retain their existing upload limits.

Quin caps upload work at 175 seconds, other generation at 235 seconds, and the chat stream at 90 seconds. Provider attempts are also bounded. A request can still return a controlled timeout if a provider stays slow. Check Vercel logs for `request_budget_exhausted` to distinguish the app's deadline from a platform timeout.

