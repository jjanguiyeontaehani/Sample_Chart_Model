# 저장소 루트에서 CPU 전용 테스트 실행. 사용: pwsh scripts/test.ps1 [pytest 인자...]
# 예) pwsh scripts/test.ps1 -m "not slow"
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
$py = if (Test-Path ".venv/Scripts/python.exe") { ".venv/Scripts/python.exe" } else { "python" }
$env:CUDA_VISIBLE_DEVICES = ""   # 테스트는 CPU 전용
& $py -m pytest @args
exit $LASTEXITCODE
