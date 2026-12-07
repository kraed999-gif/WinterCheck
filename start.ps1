param([switch]$Live, [switch]$OpenBrowser, [string]$Analyze, [string]$Mode = 'tire', [string]$TrunkPhotos, [string]$Report)
$ErrorActionPreference = 'Stop'
$venvPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
$python = Get-Command python -ErrorAction SilentlyContinue
if (Test-Path -LiteralPath $venvPython -PathType Leaf) {
    $pythonPath = $venvPython
} elseif (-not $python -or $python.Source -like '*\Microsoft\WindowsApps\*') {
    $bundled = 'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe'
    if (Test-Path -LiteralPath $bundled -PathType Leaf) {
        $pythonPath = $bundled
    } else {
        try {
            $runtime = Get-AppxPackage -Name 'OpenAI.CodexPrimaryRuntime*' |
                Sort-Object Version -Descending | Select-Object -First 1
        } catch {
            $runtime = $null
        }
        if (-not $runtime) {
            throw 'Install Python and the packages in requirements.txt.'
        }
        $pythonPath = Join-Path $runtime.InstallLocation 'dependencies/python/python.exe'
    }
} else {
    $pythonPath = $python.Source
}

if ($Live) {
    $existing = $null
    try {
        $existing = Invoke-RestMethod -Uri 'http://127.0.0.1:8766/api/live/available' -TimeoutSec 2
    } catch {}
    if ($existing.available -eq $true) {
        if ($OpenBrowser) { Start-Process 'http://127.0.0.1:8766/?live=1&mode=all' }
        exit 0
    }
    $arguments = @((Join-Path $PSScriptRoot 'wintercheck_live.py'))
    if ($OpenBrowser) { $arguments += '--open-browser' }
} elseif ($TrunkPhotos) {
    $arguments = @((Join-Path $PSScriptRoot 'check_trunk_pilot.py'), $TrunkPhotos)
    if ($Report) { $arguments += @('--output', $Report) }
} else {
    $arguments = @((Join-Path $PSScriptRoot 'app.py'))
    if ($OpenBrowser) { $arguments += '--open-browser' }
    if ($Analyze) { $arguments += @('--analyze', $Analyze, '--mode', $Mode) }
}
& $pythonPath @arguments
exit $LASTEXITCODE
