# Security Notes

ChatChat Pro keeps the local profile tenant-scoped at every metadata, vector,
embedding-cache and audit boundary. API requests must carry a signed JWT or a
hashed API key, and the authenticated tenant must match the request scope.
Viewer memberships can query but cannot ingest, update or delete documents.

Upload handling strips path components, accepts only registered parser
extensions, caps bodies at 25 MiB, writes below the tenant/knowledge-base data
directory and returns structured parser errors. Audit JSONL redacts token,
authorization, API-key, secret and password fields.

Local credentials live only in `.env.chatpro` or the generated local data
directory. Do not add those files, databases, model caches, indexes or private
documents to Git. Public deployments, TLS termination, rate limiting proxies
and external secret managers are deferred to M9.

The AutoDL GPU profile keeps models/caches/runtime under `/root/autodl-tmp` and
never stores credentials in summaries. Activation reports only variable
presence. The GPU service accepts only loopback host arguments, uses a private
PID/log directory, validates the command before stopping a PID, and exposes no
public deployment. Selected evidence excludes weights, indexes, `.env`, proxy
values, private URLs and complete service logs. Fixed revisions mitigate model
supply drift; `trust_remote_code` is enabled only for the pinned official Gemma
reranker snapshot.
