[CmdletBinding()]
param(
    [string]$Metrics,
    [string]$Log,
    [ValidateRange(0, 255)][double]$Bright = 200,
    [ValidateRange(0, 255)][double]$Dark = 150,
    [ValidateRange(0, [double]::MaxValue)][double]$FromSeconds = 0,
    [ValidateRange(0, [double]::MaxValue)][double]$ToSeconds = [double]::MaxValue
)

$ErrorActionPreference = 'Stop'
$culture = [Globalization.CultureInfo]::InvariantCulture
if (!$Metrics -and !$Log) { throw 'Specify -Metrics, -Log, or both.' }
if ($Dark -ge $Bright) { throw '-Dark must be below -Bright.' }
if ($FromSeconds -ge $ToSeconds) { throw '-FromSeconds must be before -ToSeconds.' }

function Get-PercentileSummary([double[]]$Values) {
    if (!$Values.Count) { return $null }
    [Array]::Sort($Values)
    $quantiles = [ordered]@{}
    foreach ($percentile in 50, 95) {
        $index = ($Values.Count - 1) * $percentile / 100
        $lower = [int][Math]::Floor($index)
        $upper = [int][Math]::Ceiling($index)
        $quantiles["p$percentile"] = [Math]::Round(
            $Values[$lower] + ($index - $lower) * ($Values[$upper] - $Values[$lower]), 4)
    }
    [ordered]@{ count = $Values.Count; min = $Values[0]; max = $Values[-1];
               p50 = $quantiles.p50; p95 = $quantiles.p95 }
}

function New-BrightEpisode($Start, $End, $Peak, $LeftCensored, $RightCensored) {
    [ordered]@{ start_pts_s = $Start; last_boundary_pts_s = $End;
        sampled_span_s = [Math]::Round($End - $Start, 6); peak_center_y = $Peak;
        left_censored = $LeftCensored; right_censored = $RightCensored }
}

function Measure-Clip($Path) {
    $times = [Collections.Generic.List[double]]::new()
    $luma = [Collections.Generic.List[double]]::new()
    $episodes = [Collections.Generic.List[object]]::new()
    $start = $null
    foreach ($line in [IO.File]::ReadLines((Resolve-Path -LiteralPath $Path).ProviderPath)) {
        if (!$line.Trim() -or $line -match '^\s*#') { continue }
        $fields = $line.Trim() -split '\s+'
        if ($fields.Count -ne 2) { throw "Expected two columns in $Path at: $line" }
        $at = [double]::Parse($fields[0], $culture)
        $y = [double]::Parse($fields[1], $culture)
        if ([double]::IsNaN($at) -or [double]::IsInfinity($at) -or
            [double]::IsNaN($y) -or $y -lt 0 -or $y -gt 255 -or
            ($times.Count -and $at -le $times[-1])) {
            throw "Expected increasing finite PTS and byte-scale luma in $Path at: $line"
        }
        if ($null -eq $start -and $y -ge $Bright) {
            $start = $at
            $peak = $y
            $left = !$times.Count
        }
        if ($null -ne $start -and $y -le $Dark) {
            $episodes.Add((New-BrightEpisode $start $at $peak $left $false))
            $start = $null
        } elseif ($null -ne $start) {
            $peak = [Math]::Max($peak, $y)
        }
        $times.Add($at)
        $luma.Add($y)
    }
    if (!$times.Count) { throw "No frame measurements in $Path" }
    if ($null -ne $start) {
        $episodes.Add((New-BrightEpisode $start $times[-1] $peak $left $true))
    }
    $onsets = @($episodes | Where-Object { !$_.left_censored }).Count
    $complete = @($episodes | Where-Object { !$_.left_censored -and !$_.right_censored }).Count
    $span = $times[-1] - $times[0]
    return [ordered]@{
        samples = $times.Count; first_pts_s = $times[0]; last_pts_s = $times[-1];
        sampled_span_s = [Math]::Round($span, 6);
        center_y_bytes = Get-PercentileSummary ($luma.ToArray());
        enter_y_at_least = $Bright; exit_y_at_most = $Dark;
        bright_episodes = $episodes.Count; observed_onsets = $onsets; complete_episodes = $complete;
        onsets_per_sampled_second = if ($span -gt 0) { [Math]::Round($onsets / $span, 4) };
        episodes = $episodes.ToArray()
    }
}

function Measure-GameLog($Path) {
    $original = [Collections.Generic.List[object]]::new()
    $gpu = [Collections.Generic.Dictionary[uint64,object]]::new()
    $slowGpu = [Collections.Generic.List[double]]::new()
    $stallGaps = [Collections.Generic.List[double]]::new()
    $windowFps = [Collections.Generic.List[double]]::new()
    $windowBusy = [Collections.Generic.List[double]]::new()
    $stallWindows = 0
    $exposureReads = 0
    $exposureHoldRows = 0
    $exposureWaitRows = 0
    $exposureWaitBudgetRows = 0
    $dlss = [ordered]@{ input_jump_rows = 0; input_counter_minimum = 0;
        input_next_sample_return_rows = 0; output_jump_rows = 0; output_counter_minimum = 0;
        output_only_jump_rows = 0; input_also_jumped_rows = 0;
        output_next_sample_return_rows = 0; history_reset_rows = 0 }
    $firstLogged = $null
    $lastLogged = $null
    $lastPastWindow = $false
    foreach ($line in [IO.File]::ReadLines((Resolve-Path -LiteralPath $Path).ProviderPath)) {
        if ($line -notmatch '^\[\s*(\d+\.\d+)\]') { continue }
        $at = [double]::Parse($Matches[1], $culture)
        # GPU completion may be logged after the accepted present or scene window.
        if ($line -match 'FRAME_METRICS gpu seq=(\d+) ticket=(\d+) samples=(\d+) submits=(\d+) gpu_ns=(\d+)') {
            $ticket = [uint64]$Matches[2]
            if ($gpu.ContainsKey($ticket)) {
                $gpu[$ticket].duplicate = $true
            } else {
                $gpu[$ticket] = @{
                    complete = [uint64]$Matches[3] -eq [uint64]$Matches[4] -and [uint64]$Matches[4] -gt 0;
                    duplicate = $false; ms = [double]$Matches[5] / 1e6
                }
            }
        }
        if ($at -lt $FromSeconds) { continue }
        if ($at -ge $ToSeconds) { $lastPastWindow = $true; continue }
        if ($null -eq $firstLogged) { $firstLogged = $at }
        $lastLogged = $at
        if ($line -match 'FRAME_METRICS original seq=(\d+) ticket=(\d+) present_ns=(\d+)') {
            $original.Add(@{
                at = $at; seq = [uint64]$Matches[1]; ticket = [uint64]$Matches[2];
                present_ns = [int64]$Matches[3]
            })
        } elseif ($line -match 's67: frame \d+ GPU (\d+\.\d+) ms') {
            $slowGpu.Add([double]::Parse($Matches[1], $culture))
        } elseif ($line -match 'FRAME_STALL n=\d+ gap_ms=(\d+\.\d+)') {
            $stallGaps.Add([double]::Parse($Matches[1], $culture))
        } elseif ($line -match 'original FPS=(\d+\.\d+)') {
            $windowFps.Add([double]::Parse($Matches[1], $culture))
        } elseif ($line -match 'r138: pass groups .*GPU busy (\d+\.\d+) ms') {
            $windowBusy.Add([double]::Parse($Matches[1], $culture))
        } elseif ($line -match 'FRAME_STALL_SUMMARY') {
            ++$stallWindows
        } elseif ($line -match 'exposure meter: .*raw_words=') {
            ++$exposureReads
        } elseif ($line -match 'exposure meter hold:') {
            ++$exposureHoldRows
        } elseif ($line -match 'exposure meter wait: .*outcome=(completed|budget)') {
            ++$exposureWaitRows
            if ($Matches[1] -eq 'budget') { ++$exposureWaitBudgetRows }
        } elseif ($line -match 'flashdiag: DLSS input .*; (\d+) so far;') {
            ++$dlss.input_jump_rows
            $dlss.input_counter_minimum = [Math]::Max($dlss.input_counter_minimum, [int]$Matches[1])
        } elseif ($line -match 'flashdiag2: DLSS output .*\((the scene jumped too|the input steady: DLSS''s own)\).*; (\d+) so far\)') {
            ++$dlss.output_jump_rows
            $dlss.output_counter_minimum = [Math]::Max($dlss.output_counter_minimum, [int]$Matches[2])
            if ($Matches[1] -eq 'the scene jumped too') { ++$dlss.input_also_jumped_rows }
            else { ++$dlss.output_only_jump_rows }
        } elseif ($line -match 'flashdiag: the frame after: back to the mean') {
            ++$dlss.input_next_sample_return_rows
        } elseif ($line -match 'flashdiag2: the frame after: output back to the mean') {
            ++$dlss.output_next_sample_return_rows
        } elseif ($line -match 'flashdiag2: DLSS history reset at present') {
            ++$dlss.history_reset_rows
        }
    }

    $origMissing = 0
    $origNonIncreasing = 0
    $intervals = [Collections.Generic.List[double]]::new()
    $rates = [Collections.Generic.List[double]]::new()
    for ($i = 1; $i -lt $original.Count; ++$i) {
        $a = $original[$i - 1]
        $b = $original[$i]
        if ($b.seq -gt $a.seq + 1) { $origMissing += $b.seq - $a.seq - 1 }
        if ($b.seq -le $a.seq -or $b.present_ns -le $a.present_ns) { ++$origNonIncreasing; continue }
        $ns = $b.present_ns - $a.present_ns
        $intervals.Add($ns / 1e6)
        $rates.Add(1e9 / $ns)
    }
    $origComplete = $intervals.Count -gt 0 -and !$origMissing -and !$origNonIncreasing

    $gpuMissing = 0
    $gpuIncomplete = 0
    $gpuDuplicate = 0
    $gpuMs = [Collections.Generic.List[double]]::new()
    $seenTickets = [Collections.Generic.HashSet[uint64]]::new()
    foreach ($frame in $original) {
        if (!$gpu.ContainsKey($frame.ticket)) {
            ++$gpuMissing
        } elseif (!$seenTickets.Add($frame.ticket) -or $gpu[$frame.ticket].duplicate) {
            ++$gpuDuplicate
        } elseif (!$gpu[$frame.ticket].complete) {
            ++$gpuIncomplete
        } else {
            $gpuMs.Add($gpu[$frame.ticket].ms)
        }
    }
    $gpuComplete = $origComplete -and $gpuMs.Count -eq $original.Count

    [ordered]@{
        from_process_s = $FromSeconds;
        to_process_s_exclusive = if ($ToSeconds -lt [double]::MaxValue) { $ToSeconds };
        first_log_s = $firstLogged; last_log_s = $lastLogged; log_reaches_end_bound = $lastPastWindow;
        original_accepted_rows = $original.Count;
        original_first_s = if ($original.Count) { $original[0].at };
        original_last_s = if ($original.Count) { $original[-1].at };
        original_missing_rows = $origMissing; original_out_of_order_rows = $origNonIncreasing;
        measured_original_fps = if ($origComplete) {
            [Math]::Round($intervals.Count * 1e9 / ($original[-1].present_ns - $original[0].present_ns), 4)
        };
        original_instantaneous_fps = if ($origComplete) { Get-PercentileSummary ($rates.ToArray()) };
        original_present_interval_ms = if ($origComplete) { Get-PercentileSummary ($intervals.ToArray()) };
        nvn_gpu_logged_tickets = $gpu.Count; nvn_gpu_accepted_frames_with_all_queries = $gpuMs.Count;
        nvn_gpu_accepted_frames_missing = $gpuMissing; nvn_gpu_accepted_frames_partial = $gpuIncomplete;
        nvn_gpu_accepted_frames_ambiguous = $gpuDuplicate;
        nvn_gpu_submission_sum_ms = if ($gpuComplete) { Get-PercentileSummary ($gpuMs.ToArray()) };
        s67_selected_slow_gpu_ms = Get-PercentileSummary ($slowGpu.ToArray());
        selected_composite_stall_gap_ms = Get-PercentileSummary ($stallGaps.ToArray());
        composite_summary_windows = $stallWindows;
        logged_original_fps_windows = Get-PercentileSummary ($windowFps.ToArray());
        r138_gpu_busy_window_averages_ms = Get-PercentileSummary ($windowBusy.ToArray());
        dlss_flashdiag = $dlss;
        exposure_readback_rows = $exposureReads; exposure_hold_rows = $exposureHoldRows;
        exposure_wait_rows = $exposureWaitRows; exposure_wait_budget_rows = $exposureWaitBudgetRows
    }
}

$report = [ordered]@{ percentile_method = 'Linear interpolation at (n - 1) * p.' }
if ($Metrics) { $report.video_center_luma = Measure-Clip $Metrics }
if ($Log) { $report.emulator_log = Measure-GameLog $Log }
$report | ConvertTo-Json -Depth 8
