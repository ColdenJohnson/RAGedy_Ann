git config core.longpaths true
git submodule update --init --recursive

if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
    Write-Host "Created .env from .env.example - please fill in your API keys, then re-run this script."
    exit 1
}

docker compose up --build @args
