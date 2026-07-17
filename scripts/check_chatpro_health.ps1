param(
    [string]$BaseUrl = "http://127.0.0.1:7861"
)

$ErrorActionPreference = "Stop"
$health = Invoke-RestMethod -Method Get -Uri "$BaseUrl/api/chatpro/v1/health"
$safeConfig = Invoke-RestMethod -Method Get -Uri "$BaseUrl/api/chatpro/v1/config/safe"
if ($health.status -ne "ok") {
    throw "ChatChat Pro health status is $($health.status)"
}
[pscustomobject]@{
    service = $health.service
    status = $health.status
    profile = $safeConfig.profile
    vector_backend = $safeConfig.vector_backend
    trace_backend = $safeConfig.trace_backend
}
