$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$py = Join-Path $root ".venv-dashboard\Scripts\python.exe"
$pyw = Join-Path $root ".venv-dashboard\Scripts\pythonw.exe"
$script = Join-Path $root "launch_dashboard.py"
foreach ($file in @($py, $pyw, $script)) {
    if (-not (Test-Path -LiteralPath $file)) { throw "Missing $file. Install the dashboard requirements first." }
}
Push-Location $root
try {
    & $py -c "import streamlit, plotly, predict, replay, charts; assert (predict.DATA / 'replay.csv').is_file()"
    if ($LASTEXITCODE -ne 0) { throw "F1CAST dashboard import check failed." }
} finally { Pop-Location }
$path = Join-Path ([Environment]::GetFolderPath("DesktopDirectory")) "F1CAST.lnk"
$shell = New-Object -ComObject WScript.Shell
$link = $shell.CreateShortcut($path)
if ((Test-Path -LiteralPath $path) -and $link.TargetPath -ne $pyw) {
    throw "Another shortcut exists at $path. Rename it before installing."
}
$link.TargetPath = $pyw
$link.Arguments = '"' + $script + '"'
$link.WorkingDirectory = $root
$link.Description = "Open F1CAST race predictions and analysis"
$link.Save()
$check = $shell.CreateShortcut($path)
if ($check.TargetPath -ne $pyw -or $check.Arguments -ne $link.Arguments) { throw "Shortcut verification failed." }
Write-Output $path
