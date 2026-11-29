[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('nvn', 'emu')]
    [string]$Mode,
    [string]$Window = $env:NXN1X_DRAWDIFF,
    [string]$Game
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$exe = Get-Item -LiteralPath (Join-Path $repo 'build\release\bin\NXN1X.exe')
$archive = Join-Path $repo 'logs_drawdiff'
if (-not $Window) { $Window = 'trigger:3' }
if ($Window -notmatch '^(trigger|[0-9]+):[1-9][0-9]*$') {
    throw 'Use -Window START:COUNT or -Window trigger:COUNT.'
}
if (Get-Process -Name NXN1X -ErrorAction SilentlyContinue) {
    throw 'An NXN1X process is running. Exit it before launching a capture so the trace and emulator log come from this run.'
}
if ($Game) { $Game = (Get-Item -LiteralPath $Game).FullName }

$now = Get-Date
$sessionName = $now.ToString('HHmmss_fff') + '_' + $Mode + '_' + $PID
$dir = Join-Path (Join-Path $archive $now.ToString('yyyy-MM-dd')) $sessionName
[void][IO.Directory]::CreateDirectory($dir)
$env:NXN1X_DRAWDIFF = $Window
$env:NXN1X_DRAWDIFF_PATH = $Mode
$env:NXN1X_DRAWDIFF_DIR = $dir
$env:NXN1X_DRAWDIFF_TRIGGER = Join-Path $dir 'capture.trigger'
$env:NXN1X_GPU_PATH = if ($Mode -eq 'nvn') { 'nvn' } else { 'emulation' }

Write-Host ("{0} | {1} | NXN1X built {2:yyyy-MM-dd HH:mm:ss}" -f $Mode.ToUpper(), $Window, $exe.LastWriteTime)
Write-Host "Recording directory: $dir"
$launch = @{ FilePath = $exe.FullName; WorkingDirectory = $repo; PassThru = $true }
if ($Game) { $launch.ArgumentList = '"' + $Game + '"' }
$process = Start-Process @launch
if ($Window.StartsWith('trigger:')) {
    Write-Host 'Stand in the scene, then switch to this console and press Enter to capture.'
    Write-Host 'You can also trigger capture by creating this file:' $env:NXN1X_DRAWDIFF_TRIGGER
    while (-not $process.HasExited -and -not [IO.File]::Exists($env:NXN1X_DRAWDIFF_TRIGGER)) {
        if (-not [Console]::IsInputRedirected -and [Console]::KeyAvailable) {
            if ([Console]::ReadKey($true).Key -eq [ConsoleKey]::Enter) {
                [IO.File]::WriteAllBytes($env:NXN1X_DRAWDIFF_TRIGGER, [byte[]]@())
            }
        }
        Start-Sleep -Milliseconds 120
    }
}
Write-Host 'Return to the game so it can present the requested frames, then exit NXN1X to archive the log.'
$process.WaitForExit()
$portable = Join-Path $exe.DirectoryName 'user'
$log = if (Test-Path -LiteralPath $portable -PathType Container) {
    Join-Path $portable 'log\nxn1x_log.txt'
} else {
    Join-Path $env:APPDATA 'NXN1X\log\nxn1x_log.txt'
}
$appLog = Get-Item -LiteralPath $log -ErrorAction SilentlyContinue
if ($appLog -and $appLog.LastWriteTimeUtc -ge $now.ToUniversalTime()) {
    Copy-Item -LiteralPath $appLog.FullName -Destination (Join-Path $dir 'nxn1x_log.txt')
}
$trace = Join-Path $dir ("drawdiff_{0}.jsonl" -f $Mode)
if (-not (Test-Path -LiteralPath $trace)) {
    throw "No $Mode trace was written. Check the selected GPU path, scene trigger and frame window. Run directory: $dir"
}

function Get-Header([string]$Path) {
    $reader = [IO.File]::OpenText($Path)
    try { return ($reader.ReadLine() | ConvertFrom-Json) }
    finally { $reader.Dispose() }
}

$header = Get-Header $trace
$otherMode = if ($Mode -eq 'nvn') { 'emu' } else { 'nvn' }
$candidates = Get-ChildItem -LiteralPath $archive -Recurse -File -Filter "drawdiff_$otherMode.jsonl" |
    Sort-Object LastWriteTimeUtc -Descending
$other = $null
$partial = $null
foreach ($candidate in $candidates) {
    try {
        $prior = Get-Header $candidate.FullName
        if ($prior.kind -ne 'header' -or $prior.path -ne $otherMode) { continue }
        if ($header.title -and $prior.title -and $header.title -ne $prior.title) { continue }
        if (-not $partial) { $partial = $candidate }
        $end = Get-Content -LiteralPath $candidate.FullName -Tail 1 -Encoding UTF8 | ConvertFrom-Json
        if ($end.kind -eq 'end' -and $end.status -eq 'complete' -and $end.draws -gt 0) {
            $other = $candidate
            break
        }
    } catch { continue }
}
if (-not $other) { $other = $partial }
if (-not $other) {
    Write-Host "Trace saved: $trace"
    Write-Host "Run RUN_DRAWDIFF_$($otherMode.ToUpper()).cmd at the same scene to compare."
    exit $process.ExitCode
}

$python = $null
$pythonArgs = @()
$py = Get-Command py.exe -ErrorAction SilentlyContinue
if ($py) {
    $python = $py.Source
    $pythonArgs = @('-3')
} elseif (Test-Path -LiteralPath 'C:\msys64\clangarm64\bin\python.exe') {
    $python = 'C:\msys64\clangarm64\bin\python.exe'
} else {
    foreach ($name in @('python3.exe', 'python.exe')) {
        $cmd = Get-Command $name -ErrorAction SilentlyContinue
        if ($cmd -and $cmd.Source -notlike '*\Microsoft\WindowsApps\*') {
            $python = $cmd.Source
            break
        }
    }
}
if (-not $python) {
    throw "Python 3 is required to compare the saved traces. Inputs: $trace and $($other.FullName)"
}
$nvn = if ($Mode -eq 'nvn') { $trace } else { $other.FullName }
$emu = if ($Mode -eq 'emu') { $trace } else { $other.FullName }
$report = Join-Path $dir 'comparison.md'
Write-Host "Comparing NVN $nvn"
Write-Host "      with EMU $emu"
& $python @pythonArgs (Join-Path $PSScriptRoot 'drawdiff.py') $nvn $emu --output $report
$comparisonExit = $LASTEXITCODE
if (Test-Path -LiteralPath $report) { Write-Host "Report: $report" }
if ($comparisonExit) { exit $comparisonExit }
exit $process.ExitCode
