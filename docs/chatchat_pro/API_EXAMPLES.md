# ChatChat Pro API examples

Start local-lite and assign a short-lived token to the current shell:

```powershell
.\scripts\start_chatpro_local.ps1
$env:CHATPRO_TOKEN = (.\.venv\Scripts\python.exe -m chatchat_pro issue-demo-token).Trim()
```

## Health and safe configuration

```powershell
Invoke-RestMethod http://127.0.0.1:7861/api/chatpro/v1/health
Invoke-RestMethod http://127.0.0.1:7861/api/chatpro/v1/config/safe
```

The safe configuration reports only model identifiers, backend names and
credential-presence booleans.

## Upload

```bash
curl -X POST "http://127.0.0.1:7861/api/chatpro/v1/knowledge-bases/demo/documents" \
  -H "Authorization: Bearer TOKEN" \
  -F "file=@data/chatpro/demo/employee_handbook.md;type=text/markdown"
```

## Retrieval-only query

```bash
curl -X POST "http://127.0.0.1:7861/api/chatpro/v1/retrieve" \
  -H "Authorization: Bearer TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"query":"密码验证码有效期多久","tenant_id":"local","knowledge_base_id":"demo","top_k":3}'
```

Every context contains `document_id`, `chunk_id`, source, page and stable
`citation_id`.

## Evidence-bound SSE chat

```bash
curl -N -X POST "http://127.0.0.1:7861/api/chatpro/v1/chat/stream" \
  -H "Authorization: Bearer TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"query":"密码验证码有效期多久？","tenant_id":"local","knowledge_base_id":"demo","top_k":3}'
```

The stream emits `token` events and ends with one `final` event containing the
validated answer status, evidence score and structured citations.

## Local UI and request controls

Open <http://127.0.0.1:7861/chatpro> for the dependency-free upload and SSE
demo. API requests under `/api/chatpro/v1` use the configured local timeout and
in-process rate limit; an exceeded window returns `429` with `Retry-After`, and
a request that exceeds the timeout returns `504`.
