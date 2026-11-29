[CmdletBinding(SupportsShouldProcess)]
param(
    [string]$Executable = (Join-Path $PSScriptRoot 'NXN1X.exe'),
    [string]$OutputDirectory,
    [string]$LogPath
)

$ErrorActionPreference = 'Stop'
$exe = Get-Item -LiteralPath $Executable
if ($exe.PSIsContainer -or $exe.Extension -ne '.exe') { throw 'Specify an NXN1X executable.' }
if (!$OutputDirectory) { $OutputDirectory = Join-Path $exe.DirectoryName 'captures' }
if (!$LogPath) {
    $portable = Join-Path $exe.DirectoryName 'user'
    $LogPath = if (Test-Path -LiteralPath $portable -PathType Container) {
        Join-Path $portable 'log/nxn1x_log.txt'
    } else {
        Join-Path $env:APPDATA 'NXN1X/log/nxn1x_log.txt'
    }
}

$capture = Join-Path ([IO.Path]::GetFullPath($OutputDirectory)) (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
$trace = Join-Path $capture 'flash-stage.log'
if (!$PSCmdlet.ShouldProcess($exe.FullName, "Start Ocarina flash trace in $capture")) { return }
if ((Get-Process -Name @($exe.BaseName, 'NXN1X') -ErrorAction SilentlyContinue)) {
    throw 'Close the running NXN1X instance before starting a separate capture.'
}

[void][IO.Directory]::CreateDirectory($capture)
$settings = [ordered]@{
    DM_VK_OOT_FLASH_TRACE = '1'
    DM_VK_OOT_FLASH_FILE = $trace
}
$metadata = [ordered]@{
    executable = $exe.FullName
    sha256 = (Get-FileHash -LiteralPath $exe.FullName -Algorithm SHA256).Hash
    started_utc = [DateTimeOffset]::UtcNow.ToString('o')
    exit_code = $null
    trace_environment = $settings
    inherited_meter_env = [Environment]::GetEnvironmentVariable('DM_VK_EXPOSURE_METER')
    diagnostic_log = $trace
    original_app_log = $LogPath
}
$manifest = Join-Path $capture 'capture.json'
$metadata | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $manifest -Encoding UTF8

$before = Get-Item -LiteralPath $LogPath -ErrorAction SilentlyContinue
$start = [Diagnostics.ProcessStartInfo]::new()
$start.FileName = $exe.FullName
$start.WorkingDirectory = $exe.DirectoryName
$start.UseShellExecute = $false
foreach ($key in $settings.Keys) { $start.EnvironmentVariables[$key] = $settings[$key] }

Write-Host "Ocarina flash capture: $capture"
$process = [Diagnostics.Process]::Start($start)
try {
    $process.WaitForExit()
    $metadata.exit_code = $process.ExitCode
} finally {
    $process.Dispose()
    $metadata['ended_utc'] = [DateTimeOffset]::UtcNow.ToString('o')
    $metadata | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $manifest -Encoding UTF8
}

$after = Get-Item -LiteralPath $LogPath -ErrorAction SilentlyContinue
if ($after -and $after.Length -and (!$before -or $before.LastWriteTimeUtc -ne $after.LastWriteTimeUtc -or
        $before.Length -ne $after.Length)) {
    Copy-Item -LiteralPath $after.FullName -Destination (Join-Path $capture 'nxn1x.log')
}

if (!(Test-Path -LiteralPath $trace -PathType Leaf) -or !(Get-Item -LiteralPath $trace).Length) {
    Write-Warning 'There were no flash trace rows. Start the Ocarina Switch 2 title through the native NVN Vulkan path.'
    Write-Output $capture
    return
}

$prefix = '[vk] oot-flash-stage: '
$pattern = [regex]'\b([a-zA-Z][a-zA-Z0-9_]*)=([^\s]+)'
$columns = [ordered]@{frame = $true; recorded_frame = $true; fence = $true; stage = $true; shader = $true; status = $true}
foreach ($line in [IO.File]::ReadLines($trace)) {
    if (!$line.StartsWith($prefix, [StringComparison]::Ordinal)) { continue }
    foreach ($field in $pattern.Matches($line.Substring($prefix.Length))) {
        $columns[$field.Groups[1].Value] = $true
    }
}
$csv = Join-Path $capture 'flash-stages.csv'
$stages = @('lighting', 'dlss_input', 'dlss_output')
$frames = [Collections.Generic.Dictionary[uint64,hashtable]]::new()
$meterModes = [Collections.Generic.HashSet[string]]::new()
$writer = [IO.StreamWriter]::new($csv, $false, [Text.UTF8Encoding]::new($true))
try {
    $writer.WriteLine(($columns.Keys -join ','))
    foreach ($line in [IO.File]::ReadLines($trace)) {
        if (!$line.StartsWith($prefix, [StringComparison]::Ordinal)) { continue }
        $record = @{}
        foreach ($field in $pattern.Matches($line.Substring($prefix.Length))) {
            $record[$field.Groups[1].Value] = $field.Groups[2].Value
        }
        $values = foreach ($column in $columns.Keys) {
            if ($record.ContainsKey($column)) { '"' + $record[$column].Replace('"', '""') + '"' }
            else { '""' }
        }
        $writer.WriteLine(($values -join ','))

        $stage = $record['stage']
        if ($stage -eq 'meter_output' -and $record['status'] -eq 'available' -and $record['fix'] -in @('0', '1')) {
            [void]$meterModes.Add($record['fix'])
        }
        $frame = [uint64]0
        if (($stages -notcontains $stage -and $stage -ne 'present') -or
            ![uint64]::TryParse($record['frame'], [ref]$frame) -or $frame -eq 0) { continue }
        if (!$frames.ContainsKey($frame)) { $frames[$frame] = @{} }
        $samples = $frames[$frame]
        if ($samples.ContainsKey($stage)) {
            $samples[$stage] = $null
            continue
        }
        $valid = 0
        $white = 0
        $samples[$stage] = if ($stage -eq 'present' -and $record['status'] -eq 'issued') {
            1.0
        } elseif ($record['status'] -eq 'ok' -and
            [int]::TryParse($record['valid'], [ref]$valid) -and $valid -ge 128 -and
            [int]::TryParse($record['white'], [ref]$white) -and $white -ge 0 -and $white -le $valid) {
            $white / [double]$valid
        } else { $null }
    }
} finally {
    $writer.Dispose()
}

$metadata['observed_meter_fix'] = @($meterModes | Sort-Object)
$metadata | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $manifest -Encoding UTF8
if ($meterModes.Count) {
    Write-Host ('Meter samples observed with ' + (($metadata['observed_meter_fix'] | ForEach-Object { "fix=$_" }) -join ', '))
}

$candidates = foreach ($frame in ($frames.Keys | Sort-Object)) {
    $beforeFrame = [uint64]($frame - 1)
    if (!$frames.ContainsKey($beforeFrame)) { continue }
    $current = $frames[$frame]
    $prior = $frames[$beforeFrame]
    $coverage = ($null -ne $current['present'] -and $null -ne $prior['present'])
    $changed = @()
    $row = [ordered]@{frame = $frame; previous_frame = $beforeFrame; earliest_observed = ''; changed_stages = ''}
    foreach ($stage in $stages) {
        $ratio = $current[$stage]
        $previous = $prior[$stage]
        $row["${stage}_white_ratio"] = $ratio
        $row["${stage}_previous_white_ratio"] = $previous
        if ($null -eq $ratio -or $null -eq $previous) { $coverage = $false; continue }
        if ($ratio -ge 0.25 -and $ratio - $previous -ge 0.20 - 1e-10) { $changed += $stage }
    }
    if (!$changed.Count) { continue }
    $row['earliest_observed'] = if ($coverage) { $changed[0] } else { 'indeterminate' }
    $row['changed_stages'] = $changed -join ';'
    [PSCustomObject]$row
}
if ($null -ne $candidates) {
    $candidateCsv = Join-Path $capture 'flash-candidates.csv'
    $candidates | Export-Csv -LiteralPath $candidateCsv -NoTypeInformation -Encoding UTF8
    Write-Host "White-ratio candidates: $(@($candidates).Count). Full list: $candidateCsv"
    $candidates | Select-Object -First 10 frame, earliest_observed, changed_stages | Format-Table -AutoSize | Out-Host
} else {
    Write-Host 'No comparable adjacent samples crossed the white-ratio threshold. See flash-stages.csv for coverage.'
}
Write-Output $capture
