"""Small dependency-free local demo UI for the Windows profile."""

# The inline HTML/JavaScript is intentionally shipped as one self-contained page.
# ruff: noqa: E501

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter(tags=["ChatChat Pro UI"])

_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ChatChat Pro</title>
<style>
:root{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:#1f2937;background:#f5f7fa}
body{max-width:960px;margin:0 auto;padding:28px}main{background:#fff;border:1px solid #d9dee7;padding:24px;border-radius:8px}
h1{margin-top:0;font-size:24px}label{display:block;margin:12px 0 6px;font-weight:600}
input,textarea,button{font:inherit;width:100%;box-sizing:border-box;padding:9px;border:1px solid #b9c2d0;border-radius:6px}
textarea{min-height:120px;resize:vertical}button{width:auto;background:#1769aa;color:#fff;cursor:pointer;margin:12px 8px 0 0}
button.secondary{background:#fff;color:#1769aa}.row{display:grid;grid-template-columns:1fr 1fr;gap:16px}
#status{min-height:24px;color:#566273}#answer{white-space:pre-wrap;background:#f7f9fb;border-left:3px solid #1769aa;padding:12px;margin-top:16px}
.citation{display:inline-block;margin:4px 6px 0 0;padding:3px 7px;background:#e8f2fb;border-radius:4px;font-size:12px}
@media(max-width:640px){body{padding:12px}.row{grid-template-columns:1fr}}
</style></head>
<body><main>
<h1>ChatChat Pro</h1>
<div class="row"><div><label for="token">Bearer token</label><input id="token" type="password" autocomplete="off"></div>
<div><label for="kb">Knowledge base</label><input id="kb" value="demo"></div></div>
<label for="file">Document</label><input id="file" type="file" accept=".pdf,.md,.markdown,.txt,.docx">
<button id="upload">Upload</button>
<label for="query">Question</label><textarea id="query" placeholder="输入问题"></textarea>
<button id="ask">Ask</button><button id="clear" class="secondary">Clear</button>
<div id="status"></div><div id="answer"></div><div id="citations"></div>
</main><script>
const $=id=>document.getElementById(id); const headers=()=>({Authorization:`Bearer ${$("token").value}`});
$("upload").onclick=async()=>{const f=$("file").files[0];if(!f)return;$("status").textContent="Uploading...";
const body=new FormData();body.append("file",f);const r=await fetch(`/api/chatpro/v1/knowledge-bases/${encodeURIComponent($("kb").value)}/documents`,{method:"POST",headers:headers(),body});
$("status").textContent=r.ok?`Uploaded ${f.name}`:await r.text();};
$("ask").onclick=async()=>{$("answer").textContent="";$("citations").textContent="";$("status").textContent="";
const r=await fetch("/api/chatpro/v1/chat/stream",{method:"POST",headers:{...headers(),"Content-Type":"application/json"},body:JSON.stringify({query:$("query").value,tenant_id:"local",knowledge_base_id:$("kb").value,top_k:5})});
if(!r.ok){$("status").textContent=await r.text();return}const reader=r.body.getReader(),decoder=new TextDecoder();let buffer="";
while(true){const {value,done}=await reader.read();if(done)break;buffer+=decoder.decode(value,{stream:true});const lines=buffer.split("\\n");buffer=lines.pop();for(const line of lines){if(!line.startsWith("data:"))continue;try{const e=JSON.parse(line.slice(5));if(e.delta)$("answer").textContent+=e.delta;if(e.answer){$("answer").textContent=e.answer.text;$("citations").replaceChildren(...(e.answer.citations||[]).map(c=>{const node=document.createElement("span");node.className="citation";node.textContent=c.citation_id;return node;}));if(e.answer.status!=="answered")$("status").textContent=e.answer.status;}}catch{}}}};
$("clear").onclick=()=>{$("answer").textContent="";$("citations").textContent="";$("status").textContent="";};
</script></body></html>"""


@router.get("/chatpro", response_class=HTMLResponse, include_in_schema=False)
async def local_demo_ui() -> HTMLResponse:
    return HTMLResponse(_HTML)
