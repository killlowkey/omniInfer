$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
docker compose version
if ($LASTEXITCODE) { throw 'Install Docker Compose v2 first' }
function New-OmniCredential {
    $bytes = New-Object byte[] 32
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
    return [BitConverter]::ToString($bytes).Replace('-', '')
}
if (-not (Test-Path -LiteralPath .env)) {
    @("OMNI_ADMIN_PASSWORD=$(New-OmniCredential)", "OMNI_WORKER_TOKEN=$(New-OmniCredential)") | Set-Content -Path .env -Encoding ascii
    icacls .env /inheritance:r /grant:r "$($env:USERNAME):(R,W)" | Out-Null
}
docker compose --env-file .env -f docker-compose.yml up -d --build --wait
if ($LASTEXITCODE) { throw 'Deployment failed' }
Write-Output 'OmniInfer http://127.0.0.1:8080 - sign in as admin with OMNI_ADMIN_PASSWORD in deploy/.env'
