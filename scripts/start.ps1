param(
    [switch]$Reload,
    [switch]$SkipMcpWarmup
)

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot

$pythonPath = Join-Path $projectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $pythonPath -PathType Leaf)) {
    throw "Virtual environment not found at $pythonPath. Create it and install requirements.txt first."
}

Write-Host "Checking Python dependencies..."
& $pythonPath -c "import fastapi, duckdb, telegram, langchain, langchain_mcp_adapters, sentence_transformers"

if ($LASTEXITCODE -ne 0) {
    throw "Python dependency check failed. Install requirements.txt into .venv."
}

$preflightArguments = @("-m", "scripts.preflight")
if (-not $SkipMcpWarmup) {
    $preflightArguments += "--warmup-mcp"
}

& $pythonPath @preflightArguments

if ($LASTEXITCODE -ne 0) {
    throw "Google Calendar preflight failed."
}

$uvicornArguments = @(
    "-m", "uvicorn",
    "app.main:app",
    "--host", "127.0.0.1",
    "--port", "8001"
)

if ($Reload) {
    $uvicornArguments += "--reload"
}

Write-Host "Starting LitKit health endpoint. Telegram polling is deferred."
& $pythonPath @uvicornArguments

exit $LASTEXITCODE
