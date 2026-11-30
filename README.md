

## Study retrieval

Set GROQ_API_KEYS and TAVILY_API_KEYS to comma-separated provider keys for generation and web research. Each service also accepts its corresponding singular environment variable. Shared provider quotas can still limit requests.

Set `VOYAGE_API_KEY` or comma-separated `VOYAGE_API_KEYS` for PDF indexing and document search. Quin tries the compatible 1024-dimensional Voyage 4 Lite, Voyage 4, and Voyage 4 Large models in that order, skipping model/key pairs that are cooling down. Upload PDFs with selectable text. Scanned pages without a text layer are skipped.

The backend uses the `quin_vector_index` Atlas index. For existing chunks that have only Gemini vectors, run `uv run python -m app.services.reindex_embeddings` from the backend directory to add Voyage vectors. The backfill can be rerun and preserves existing vectors. Verify that the Atlas index is queryable after migration.
## Deploy on Vercel Hobby

1. Set the project's root to this backend directory and use the FastAPI preset. The app entry point is `app/main.py`. Keep Fluid Compute enabled. This project sets a 300-second function maximum and deploys to Mumbai (`bom1`). Use a region close to your MongoDB cluster if it lives elsewhere.
2. Set `MONGODB_URI`, `DB_NAME` if using a different database, `JWT_SECRET`, `GROQ_API_KEYS`, and `VOYAGE_API_KEYS` in the Vercel dashboard. Keep your existing JWT secret if you want current sessions to remain valid. Use `TAVILY_API_KEYS` for web research. Image transcription uses the Groq key pool unless you set `GROQ_VISION_API_KEYS` separately.
3. Set `MAIL_RELAY_URL=https://smtp-service-navy.vercel.app/api/send` and set `MAIL_RELAY_KEY` to the same secret configured on the SMTP relay. The relay takes precedence when configured. With both relay variables unset, the backend can use `RESEND_API_KEY` with a verified `EMAIL_FROM`, or `EMAIL` and `APP_PASSWORD` for direct Gmail SMTP.
4. From the backend directory, run `uv sync --locked`, then `uv run --locked python -m app.setup_database` against the deployment database. Wait for Atlas to show that `quin_vector_index` is queryable. Production requests skip index creation at startup.
5. Deploy from this backend directory. Check `/api/health`, a small upload, a Study Tools request, and chat streaming. Point Expo at `EXPO_PUBLIC_QUIN_API_URL=https://YOUR-PROJECT.vercel.app/api`. For a custom Vercel domain, also set `EXPO_PUBLIC_VERCEL_UPLOADS=1` in the frontend.

Vercel Hobby caps each function payload at 4.5 MB. Updated Expo clients send Library files up to 10 MiB in authenticated parts and finalize them using the existing ingestion pipeline. Downloads use numbered parts as well. Incomplete uploads expire after 30 minutes. Older Expo builds keep their original direct-upload limit. For larger AI Pack inputs, first add files to Library, then select the indexed PDFs when creating the pack. The AI Pack direct multipart route still targets 4 MiB including overhead.

Quin caps upload work at 175 seconds, other generation at 235 seconds, and the chat stream at 90 seconds. Provider attempts are also bounded. A request can still return a controlled timeout if a provider stays slow. Check Vercel logs for `request_budget_exhausted` to distinguish the app's deadline from a platform timeout.


API responses include a Server-Timing header for time to response start. Chat logs also report retrieval, first model content, generation, and persistence. Plain study chat streams Markdown while grounded answers and study activities are validated before delivery. Library transfers use raw 3 MiB parts and retain the 10 MiB per-file application limit.
