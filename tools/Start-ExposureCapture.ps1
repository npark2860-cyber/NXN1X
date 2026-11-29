[CmdletBinding(SupportsShouldProcess)]
param(
    [Parameter(Mandatory)][string]$Executable,
    [Parameter(Mandatory)][ValidateSet('A', 'B')][string]$Mode,
    [Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]*$')][string]$Scene,
    [string]$OutputDirectory,
    [string]$LogPath,
    [switch]$ExposureTrace,
    [switch]$DescriptorTrace,
    [switch]$ExposureHold,
    [ValidateRange(0, 4000)][int]$ExposureWaitUs = 0,
    [ValidateSet('import', 'copy')][string]$PoolMode,
    [switch]$OccS3
)

$ErrorActionPreference = 'Stop'
$exe = Get-Item -LiteralPath $Executable
if ($exe.PSIsContainer -or $exe.Extension -ne '.exe') { throw 'Specify an NXN1X executable.' }
if ($ExposureHold -and $Mode -ne 'B') { throw '-ExposureHold requires mode B.' }
if (!$OutputDirectory) { $OutputDirectory = Join-Path (Split-Path $PSScriptRoot) 'build/exposure-captures' }

if (!$LogPath) {
    $portable = Join-Path $exe.DirectoryName 'user'
    $LogPath = if (Test-Path -LiteralPath $portable -PathType Container) {
        Join-Path $portable 'log/nxn1x_log.txt'
    } else {
        Join-Path $env:APPDATA 'NXN1X/log/nxn1x_log.txt'
    }
}

$settings = [ordered]@{
    DM_VK_FRAME_METRICS = '1'
    DM_VK_EXPOSURE_METER = if ($Mode -eq 'B') { '1' } else { '0' }
    DM_VK_EXPOSURE_TRACE = if ($ExposureTrace) { '1' } else { '0' }
    DM_VK_EXPOSURE_HOLD = if ($ExposureHold) { '1' } else { '0' }
    DM_VK_EXPOSURE_WAIT_US = [string]$ExposureWaitUs
    DM_VK_OOT_DESC_DIAG = if ($DescriptorTrace) { '1' } else { '0' }
}
if ($OccS3) {
    # Match the established S3 launch profile while keeping survey/readback separate.
    $settings.NXN1X_POOL_MODE = 'import'
    $settings.DM_VK_ASYNC = '1'
    $settings.NXN1X_THREADCPU = '1'
    $settings.DM_VK_PASS_TIMES = '0'
    $settings.DM_NVN_GPU_OWN_AFTER_CPU = '0'
    $settings.DM_VK_PARALLEL = '2'
    $settings.DM_VK_OCCDIAG = '1'
    $settings.DM_VK_OCC2 = 's3'
}
if ($PoolMode) { $settings.NXN1X_POOL_MODE = $PoolMode }

$runName = '{0}_{1}_{2}' -f (Get-Date -Format 'yyyyMMdd_HHmmss_fff'), $Scene, $Mode
$root = [IO.Path]::GetFullPath($OutputDirectory)
$runDirectory = Join-Path $root $runName
if (!$PSCmdlet.ShouldProcess($exe.FullName, "Launch exposure mode $Mode and capture to $runDirectory")) { return }
if (Get-Process -Name @($exe.BaseName, 'NXN1X') -ErrorAction SilentlyContinue) {
    throw 'Close the running NXN1X instance before capturing a new log.'
}

if (!(Test-Path -LiteralPath $root -PathType Container)) {
    New-Item -ItemType Directory -Path $root -Force | Out-Null
}
[IO.Directory]::CreateDirectory($runDirectory) | Out-Null
$start = [Diagnostics.ProcessStartInfo]::new()
$start.FileName = $exe.FullName
$start.WorkingDirectory = $exe.DirectoryName
$start.UseShellExecute = $false
foreach ($key in $settings.Keys) { $start.EnvironmentVariables[$key] = $settings[$key] }

$before = Get-Item -LiteralPath $LogPath -ErrorAction SilentlyContinue
$binaryHash = (Get-FileHash -LiteralPath $exe.FullName -Algorithm SHA256).Hash
Write-Host "Mode $Mode / $Scene. Load the same save and run the same scene in each capture, then close NXN1X."
$process = [Diagnostics.Process]::Start($start)
try {
    $process.WaitForExit()
    $exitCode = $process.ExitCode
} finally {
    $process.Dispose()
}

$after = Get-Item -LiteralPath $LogPath -ErrorAction SilentlyContinue
if (!$after -or ($before -and $after.LastWriteTimeUtc -eq $before.LastWriteTimeUtc -and
    $after.Length -eq $before.Length)) {
    throw "No fresh log at $LogPath. Check whether -LogPath needs a different location."
}
$archived = Join-Path $runDirectory 'nxn1x.log'
Copy-Item -LiteralPath $after.FullName -Destination $archived
[ordered]@{
    mode = $Mode; scene = $Scene; executable = $exe.FullName; sha256 = $binaryHash;
    exit_code = $exitCode; settings = $settings
} | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $runDirectory 'capture.json') -Encoding utf8
if ($exitCode) { Write-Warning "NXN1X exited with code $exitCode. The log was captured." }
$archived
