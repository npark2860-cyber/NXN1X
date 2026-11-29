[CmdletBinding()]
param(
    [string]$TraceLog,
    [string]$OutputDirectory
)

$ErrorActionPreference = 'Stop'
if (!$TraceLog) {
    $captureRoot = Join-Path $PSScriptRoot 'captures'
    $latest = Get-ChildItem -LiteralPath $captureRoot -Directory -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTimeUtc -Descending | ForEach-Object { Join-Path $_.FullName 'flash-stage.log' } |
        Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
    if (!$latest) { throw 'No capture found. Open NXN1X.exe from this diagnostic folder and close it after playing Ocarina.' }
    $TraceLog = $latest
}
$trace = (Get-Item -LiteralPath $TraceLog).FullName
if (!$OutputDirectory) { $OutputDirectory = Split-Path -Parent $trace }
$output = [IO.Path]::GetFullPath($OutputDirectory)
[void][IO.Directory]::CreateDirectory($output)
$prefix = '[vk] oot-flash-stage: '
$pattern = [regex]'\b([a-zA-Z][a-zA-Z0-9_]*)=([^\s]+)'
$columns = [ordered]@{frame = $true; recorded_frame = $true; fence = $true; stage = $true; shader = $true; status = $true}
$colors = @('compose_scene', 'compose_bloom', 'lighting', 'dlss_input', 'dlss_output')
$compose = @('compose_scene', 'compose_bloom', 'applied_gain', 'lighting')
$statistics = @('samples', 'valid', 'white', 'mean', 'peak')
$gainFields = @('value', 'raw_bits', 'bloom_exp', 'c3_words', 'source')
$frames = [Collections.Generic.Dictionary[uint64,hashtable]]::new()
$draws = [Collections.Generic.Dictionary[string,object]]::new()
$meterModes = [Collections.Generic.HashSet[string]]::new()
$meterByFrame = @{}

function Add-StageRow($stages, $stage, $record) {
    if ($stages.ContainsKey($stage)) { $stages[$stage].Count++; return }
    $stages[$stage] = [pscustomobject]@{Count = 1; Record = $record}
}

function Get-StageStatus($entry) {
    if ($null -eq $entry) { return 'missing' }
    if ($entry.Count -gt 1) { return 'duplicate' }
    if (!$entry.Record['status']) { return 'unknown' }
    return $entry.Record['status']
}

function Get-WhiteRatio($entry) {
    $valid = 0
    $white = 0
    if ((Get-StageStatus $entry) -eq 'ok' -and
        [int]::TryParse($entry.Record['valid'], [ref]$valid) -and $valid -ge 128 -and $valid -le 256 -and
        [int]::TryParse($entry.Record['white'], [ref]$white) -and $white -ge 0 -and $white -le $valid) {
        return $white / [double]$valid
    }
}

function Read-Number($text) {
    $number = 0.0
    if ([double]::TryParse($text, [Globalization.NumberStyles]::Float,
            [Globalization.CultureInfo]::InvariantCulture, [ref]$number) -and
        ![double]::IsNaN($number) -and ![double]::IsInfinity($number)) { return $number }
}

function Get-CapturedBefore($source, $target) {
    $from = Read-Number $source['capture_ns']
    $to = Read-Number $target['capture_ns']
    if ($null -ne $from -and $null -ne $to) { return $from -lt $to }
}

foreach ($line in [IO.File]::ReadLines($trace)) {
    if (!$line.StartsWith($prefix, [StringComparison]::Ordinal)) { continue }
    foreach ($field in $pattern.Matches($line.Substring($prefix.Length))) {
        $columns[$field.Groups[1].Value] = $true
    }
}

$count = 0
$csv = Join-Path $output 'flash-stages.csv'
$writer = [IO.StreamWriter]::new($csv, $false, [Text.UTF8Encoding]::new($true))
try {
    $writer.WriteLine(($columns.Keys -join ','))
    foreach ($line in [IO.File]::ReadLines($trace)) {
        if (!$line.StartsWith($prefix, [StringComparison]::Ordinal)) { continue }
        $count++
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
        if (![uint64]::TryParse($record['frame'], [ref]$frame) -or $frame -eq 0) { continue }
        if ($stage -like 'meter_*') {
            if (!$meterByFrame.ContainsKey($frame)) { $meterByFrame[$frame] = [Collections.Generic.List[hashtable]]::new() }
            $meterByFrame[$frame].Add($record)
            continue
        }
        if ($colors -notcontains $stage -and $stage -notin @('present', 'applied_gain')) { continue }
        if (!$frames.ContainsKey($frame)) { $frames[$frame] = @{stages = @{}; draws = [Collections.Generic.List[object]]::new()} }
        $state = $frames[$frame]
        Add-StageRow $state.stages $stage $record
        if ($compose -notcontains $stage) { continue }

        $fence = [uint64]0
        $drawId = [uint64]0
        $identified = [uint64]::TryParse($record['fence'], [ref]$fence) -and $fence -ne 0 -and
                      [uint64]::TryParse($record['eval'], [ref]$drawId) -and $drawId -ne 0
        $key = if ($identified) { "$frame/$fence/$drawId/$($record['shader'])" } else { "unidentified/$count" }
        if (!$draws.ContainsKey($key)) {
            $draw = [pscustomobject]@{Frame = $frame; Fence = $record['fence']; Eval = $record['eval'];
                Identified = $identified; Stages = @{}; Coverage = 'incomplete'}
            $draws[$key] = $draw
            $state.draws.Add($draw)
        }
        Add-StageRow $draws[$key].Stages $stage $record
    }
} finally {
    $writer.Dispose()
}

$completeDraws = 0
if ($draws.Count) {
    $composeReport = foreach ($frame in ($frames.Keys | Sort-Object)) {
        foreach ($draw in $frames[$frame].draws) {
            $row = [ordered]@{frame = $frame; fence = $draw.Fence; eval = $draw.Eval; draw_coverage = ''; draws_in_frame = $frames[$frame].draws.Count}
            $coverage = 'complete'
            foreach ($stage in $compose) {
                $entry = $draw.Stages[$stage]
                $status = Get-StageStatus $entry
                $row["${stage}_status"] = $status
                $row["${stage}_records"] = if ($entry) { $entry.Count } else { 0 }
                $row["${stage}_capture_ns"] = if ($entry -and $entry.Count -eq 1) { $entry.Record['capture_ns'] }
                if ($status -eq 'duplicate') { $coverage = 'duplicate_stage' }
                if ($status -ne 'ok' -and $coverage -eq 'complete') { $coverage = 'incomplete' }
                $fields = if ($stage -eq 'applied_gain') { $gainFields } else { $statistics }
                foreach ($field in $fields) {
                    $row["${stage}_$field"] = if ($entry -and $entry.Count -eq 1) { $entry.Record[$field] }
                }
            }
            if (!$draw.Identified) { $coverage = 'missing_draw_identity' }
            $anchor = $frames[$frame].stages['present']
            if ($coverage -eq 'complete' -and ((Get-StageStatus $anchor) -ne 'issued' -or
                [uint64]$anchor.Record['fence'] -lt [uint64]$draw.Fence)) { $coverage = 'unpaired_present' }
            $draw.Coverage = $coverage
            $row['draw_coverage'] = $coverage
            if ($coverage -eq 'complete') { $completeDraws++ }
            [pscustomobject]$row
        }
    }
    $composeReport | Export-Csv -LiteralPath (Join-Path $output 'flash-compose.csv') -NoTypeInformation -Encoding UTF8
    Write-Host "Composition draws with all four stages: $completeDraws/$($draws.Count). See flash-compose.csv."
}

$candidates = foreach ($frame in ($frames.Keys | Sort-Object)) {
    $before = [uint64]($frame - 1)
    if (!$frames.ContainsKey($before)) { continue }
    $current = $frames[$frame]
    $prior = $frames[$before]
    $coverage = $true
    $changed = @()
    $row = [ordered]@{frame = $frame; previous_frame = $before; earliest_observed = ''; changed_stages = ''; full_coverage = $false}
    foreach ($stage in $colors) {
        $ratio = Get-WhiteRatio $current.stages[$stage]
        $previous = Get-WhiteRatio $prior.stages[$stage]
        $row["${stage}_white_ratio"] = $ratio
        $row["${stage}_previous_white_ratio"] = $previous
        if ($null -eq $ratio -or $null -eq $previous) { $coverage = $false; continue }
        if ($ratio -ge 0.25 -and $ratio - $previous -ge 0.20 - 1e-10) { $changed += $stage }
    }
    if (!($changed | Where-Object { $_ -in @('lighting', 'dlss_input', 'dlss_output') })) { continue }

    foreach ($side in @('current', 'previous')) {
        $state = if ($side -eq 'current') { $current } else { $prior }
        $present = Get-StageStatus $state.stages['present']
        if ($present -ne 'issued') { $coverage = $false }
        $row["${side}_present_status"] = $present
        foreach ($stage in $colors) {
            $entry = $state.stages[$stage]
            $row["${side}_${stage}_status"] = Get-StageStatus $entry
            foreach ($field in $statistics) {
                $row["${side}_${stage}_$field"] = if ($entry -and $entry.Count -eq 1) { $entry.Record[$field] }
            }
        }
        $draw = if ($state.draws.Count -eq 1) { $state.draws[0] }
        $drawCoverage = if ($draw) { $draw.Coverage } elseif ($state.draws.Count) { 'multiple_draws' } else { 'missing' }
        if ($drawCoverage -ne 'complete') { $coverage = $false }
        $row["${side}_draw_coverage"] = $drawCoverage
        $row["${side}_compose_fence"] = $draw.Fence
        $row["${side}_compose_eval"] = $draw.Eval
        $gain = if ($draw) { $draw.Stages['applied_gain'] }
        $row["${side}_applied_gain_status"] = Get-StageStatus $gain
        foreach ($field in $gainFields) {
            $row["${side}_applied_gain_$field"] = if ($gain -and $gain.Count -eq 1) { $gain.Record[$field] }
        }
        $input = $state.stages['dlss_input']
        $outputStage = $state.stages['dlss_output']
        $dlssEval = if ((Get-StageStatus $input) -eq 'ok') { $input.Record['eval'] }
        if (!$dlssEval -or $dlssEval -eq '0' -or (Get-StageStatus $outputStage) -ne 'ok' -or
            $dlssEval -ne $outputStage.Record['eval'] -or $input.Record['fence'] -ne $outputStage.Record['fence']) {
            $coverage = $false
        }
    }
    $row['upstream_observed'] = 'indeterminate'
    $row['upstream_changed_metrics'] = ''
    $row['changed_probes_before_output_probe'] = $null
    $metrics = @(@('compose_scene', 'mean', 0.01), @('compose_bloom', 'mean', 0.01),
                 @('applied_gain', 'value', 0.001), @('applied_gain', 'bloom_exp', 0.001))
    foreach ($entry in $metrics) { $row["$($entry[0])_$($entry[1])_ratio"] = $null }
    if ($coverage) {
        $draw = $current.draws[0].Stages
        $prevDraw = $prior.draws[0].Stages
        $upstream = @()
        $parsed = $true
        $probesOrdered = $true
        foreach ($entry in $metrics) {
            $stage, $field, $floor = $entry
            $metric = "${stage}_$field"
            $now = Read-Number $draw[$stage].Record[$field]
            $was = Read-Number $prevDraw[$stage].Record[$field]
            if ($null -eq $now -or $null -eq $was) {
                if ($field -ne 'bloom_exp') { $parsed = $false }
                continue
            }
            $row["${metric}_ratio"] = if ($was -ne 0) { $now / $was }
            if ([math]::Abs($now - $was) -lt [math]::Max($floor, [math]::Abs($was) * 0.25)) { continue }
            $upstream += $metric
            if (!(Get-CapturedBefore $draw[$stage].Record $draw['lighting'].Record) -or
                !(Get-CapturedBefore $prevDraw[$stage].Record $prevDraw['lighting'].Record)) { $probesOrdered = $false }
        }
        # These are same-draw descriptor probes. Capturing them before the
        # output probe does not put either probe before the actual draw.
        $row['upstream_observed'] = if (!$parsed) { 'indeterminate' }
            elseif ($upstream.Count) { 'same_draw_change_order_uncertain' }
            else { 'no_threshold_crossing' }
        if ($upstream.Count) { $row['changed_probes_before_output_probe'] = $probesOrdered }
        $row['upstream_changed_metrics'] = $upstream -join ';'
    }
    $row['meter_rows_previous'] = if ($meterByFrame.ContainsKey($before)) { $meterByFrame[$before].Count } else { 0 }
    $row['meter_rows_candidate'] = if ($meterByFrame.ContainsKey($frame)) { $meterByFrame[$frame].Count } else { 0 }
    $after = [uint64]($frame + 1)
    $row['meter_rows_next'] = if ($meterByFrame.ContainsKey($after)) { $meterByFrame[$after].Count } else { 0 }
    $row['full_coverage'] = $coverage
    $row['earliest_observed'] = if (!$coverage) { 'indeterminate' }
        elseif ($changed -contains 'compose_scene' -and $changed -contains 'compose_bloom') { 'compose_scene+compose_bloom' }
        else { $changed[0] }
    $row['changed_stages'] = $changed -join ';'
    [pscustomobject]$row
}
if ($null -ne $candidates) {
    $candidateCsv = Join-Path $output 'flash-candidates.csv'
    $candidates | Export-Csv -LiteralPath $candidateCsv -NoTypeInformation -Encoding UTF8
    $meterWindows = foreach ($candidate in $candidates) {
        foreach ($delta in @(-1, 0, 1)) {
            $frame = [uint64]($candidate.frame + $delta)
            foreach ($record in $meterByFrame[$frame]) {
                $row = [ordered]@{candidate = $candidate.frame; neighbor_offset = $delta}
                foreach ($column in $columns.Keys) { $row[$column] = $record[$column] }
                [pscustomobject]$row
            }
        }
    }
    if ($meterWindows) { $meterWindows | Export-Csv -LiteralPath (Join-Path $output 'flash-meter-windows.csv') -NoTypeInformation -Encoding UTF8 }
    Write-Host "White-ratio candidates: $(@($candidates).Count). Full list: $candidateCsv"
    $candidates | Select-Object -First 10 frame, earliest_observed, changed_stages, full_coverage | Format-Table -AutoSize | Out-Host
} else {
    Write-Host 'No comparable adjacent samples crossed the white-ratio threshold. See flash-stages.csv for coverage.'
}

[pscustomobject]@{stage_rows = $count; composition_draws = $draws.Count; complete_composition_draws = $completeDraws;
    candidate_frames = @($candidates | Where-Object { $null -ne $_ }).Count; observed_meter_fix = @($meterModes | Sort-Object)}
