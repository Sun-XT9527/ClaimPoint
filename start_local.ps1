$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$projectPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) {
    Write-Host '请先按 README.md 创建独立环境并安装依赖。'
    exit 1
}
$env:PYTHONIOENCODING = 'utf-8'
& $projectPython (Join-Path $PSScriptRoot 'run.py')
