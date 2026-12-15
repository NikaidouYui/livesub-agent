[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [string[]]$InputPath,

    [string]$OutputDir,
    [string]$Start,
    [string]$End,
    [string]$Duration,
    [double]$WarnDeltaSeconds = 1.0,
    [switch]$AllowUnsafeOutputDir,
    [switch]$SkipLayoutValidation,
    [switch]$SelfCheck
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Resolve-Tool {
    param(
        [string]$Name,
        [string[]]$Candidates
    )

    foreach ($candidate in $Candidates) {
        if ([string]::IsNullOrWhiteSpace($candidate)) {
            continue
        }

        $expanded = [Environment]::ExpandEnvironmentVariables($candidate)
        if (Test-Path -LiteralPath $expanded) {
            return (Resolve-Path -LiteralPath $expanded).ProviderPath
        }
    }

    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if ($null -ne $cmd) {
        return $cmd.Source
    }

    return $null
}

function Convert-TimecodeToSeconds {
    param([string]$Value)

    if ([string]::IsNullOrWhiteSpace($Value)) {
        return $null
    }

    $text = $Value.Trim()
    if ($text -match '^\d+(\.\d+)?$') {
        return [double]::Parse($text, [Globalization.CultureInfo]::InvariantCulture)
    }

    $match = [regex]::Match($text, '^(?:(\d+):)?([0-5]?\d):([0-5]?\d(?:\.\d+)?)$')
    if (-not $match.Success) {
        throw "Invalid timecode '$Value'. Use seconds or HH:MM:SS.mmm."
    }

    $hours = 0
    if ($match.Groups[1].Success) {
        $hours = [int]$match.Groups[1].Value
    }

    $minutes = [int]$match.Groups[2].Value
    $seconds = [double]::Parse($match.Groups[3].Value, [Globalization.CultureInfo]::InvariantCulture)
    return ($hours * 3600.0) + ($minutes * 60.0) + $seconds
}

function Format-SecondsForFfmpeg {
    param([double]$Seconds)

    if ($Seconds -lt 0) {
        throw "Time value cannot be negative."
    }

    $ts = [TimeSpan]::FromSeconds($Seconds)
    $totalHours = [int][Math]::Floor($ts.TotalHours)
    return ("{0:00}:{1:00}:{2:00}.{3:000}" -f $totalHours, $ts.Minutes, $ts.Seconds, $ts.Milliseconds)
}

function Convert-TimeLabel {
    param([double]$Seconds)

    return (Format-SecondsForFfmpeg $Seconds) -replace '[:\.]', ''
}

function Get-MediaDurationSeconds {
    param(
        [string]$FfmpegPath,
        [string]$Path
    )

    $oldPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $output = & $FfmpegPath -hide_banner -i $Path 2>&1 | ForEach-Object { $_.ToString() } | Out-String
    }
    finally {
        $ErrorActionPreference = $oldPreference
    }

    $match = [regex]::Match($output, 'Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)')
    if (-not $match.Success) {
        return $null
    }

    $hours = [int]$match.Groups[1].Value
    $minutes = [int]$match.Groups[2].Value
    $seconds = [double]::Parse($match.Groups[3].Value, [Globalization.CultureInfo]::InvariantCulture)
    return ($hours * 3600.0) + ($minutes * 60.0) + $seconds
}

function Get-OutputPaths {
    param(
        [string]$Source,
        [string]$TargetDir,
        [Nullable[double]]$StartSeconds,
        [Nullable[double]]$EndSeconds,
        [Nullable[double]]$DurationSeconds
    )

    $baseName = [IO.Path]::GetFileNameWithoutExtension($Source)
    if ($null -ne $StartSeconds) {
        $startLabel = Convert-TimeLabel $StartSeconds
        if ($null -ne $EndSeconds) {
            $endLabel = Convert-TimeLabel $EndSeconds
            $suffix = ".audio.$startLabel-$endLabel.timeline.flac"
        }
        elseif ($null -ne $DurationSeconds) {
            $durationLabel = Convert-TimeLabel $DurationSeconds
            $suffix = ".audio.$startLabel-dur$durationLabel.timeline.flac"
        }
        else {
            $suffix = ".audio.$startLabel.timeline.flac"
        }
    }
    else {
        $suffix = ".audio.timeline.flac"
    }

    $flac = Join-Path $TargetDir ($baseName + $suffix)
    $sourceFull = [IO.Path]::GetFullPath($Source)
    $flacFull = [IO.Path]::GetFullPath($flac)
    if ($sourceFull.Equals($flacFull, [StringComparison]::OrdinalIgnoreCase)) {
        $flac = Join-Path $TargetDir ($baseName + ".copy" + $suffix)
    }

    $stem = [IO.Path]::Combine([IO.Path]::GetDirectoryName($flac), [IO.Path]::GetFileNameWithoutExtension($flac))
    return @{
        Flac = $flac
        Log = $stem + ".ffmpeg.log"
        Json = [IO.Path]::ChangeExtension($flac, ".json")
    }
}

function Test-LiveProjectRoot {
    param([string]$Directory)

    if ([string]::IsNullOrWhiteSpace($Directory) -or -not (Test-Path -LiteralPath $Directory -PathType Container)) {
        return $false
    }

    $hasReadme = Test-Path -LiteralPath (Join-Path $Directory "README.md") -PathType Leaf
    if (-not $hasReadme) {
        return $false
    }

    $hasLyrics = Test-Path -LiteralPath (Join-Path $Directory "歌词") -PathType Container
    $hasAnalysis = Test-Path -LiteralPath (Join-Path $Directory "asr-analysis") -PathType Container
    $hasAudio = Test-Path -LiteralPath (Join-Path $Directory "音频") -PathType Container
    return ($hasLyrics -or $hasAnalysis -or $hasAudio)
}

function Find-LiveProjectRoot {
    param([string]$SourceDir)

    if ([string]::IsNullOrWhiteSpace($SourceDir) -or -not (Test-Path -LiteralPath $SourceDir -PathType Container)) {
        return $null
    }

    $current = Get-Item -LiteralPath $SourceDir
    for ($i = 0; $i -lt 8 -and $null -ne $current; $i++) {
        if (Test-LiveProjectRoot $current.FullName) {
            return $current.FullName
        }
        $current = $current.Parent
    }

    return $null
}

function Find-LiveProjectRootFromPath {
    param([string]$Path)

    if ([string]::IsNullOrWhiteSpace($Path)) {
        return $null
    }

    $full = [IO.Path]::GetFullPath($Path)
    $candidate = $full
    if (-not (Test-Path -LiteralPath $candidate -PathType Container)) {
        $candidate = Split-Path -Parent $candidate
    }

    while (-not [string]::IsNullOrWhiteSpace($candidate) -and -not (Test-Path -LiteralPath $candidate -PathType Container)) {
        $candidate = Split-Path -Parent $candidate
    }

    if ([string]::IsNullOrWhiteSpace($candidate)) {
        return $null
    }

    return Find-LiveProjectRoot $candidate
}

function Test-SameDirectory {
    param(
        [string]$Left,
        [string]$Right
    )

    $leftFull = [IO.Path]::GetFullPath($Left).TrimEnd([IO.Path]::DirectorySeparatorChar, [IO.Path]::AltDirectorySeparatorChar)
    $rightFull = [IO.Path]::GetFullPath($Right).TrimEnd([IO.Path]::DirectorySeparatorChar, [IO.Path]::AltDirectorySeparatorChar)
    return $leftFull.Equals($rightFull, [StringComparison]::OrdinalIgnoreCase)
}

function Assert-LiveAudioOutputDir {
    param(
        [string]$ProjectRoot,
        [string]$TargetDir,
        [bool]$IsClip,
        [bool]$AllowUnsafe
    )

    if ([string]::IsNullOrWhiteSpace($ProjectRoot)) {
        return
    }
    if ($AllowUnsafe) {
        Write-Warning "AllowUnsafeOutputDir is set; skipping live-project audio layout guard for $TargetDir"
        return
    }

    $expectedSamples = Join-Path $ProjectRoot "asr-analysis\audio\samples"
    $expectedFull = Join-Path $ProjectRoot "音频"
    $expectedSourceMirror = Join-Path $ProjectRoot "asr-analysis\audio\source"
    $expectedLive = Join-Path $ProjectRoot "live"
    if ($IsClip) {
        if (-not (Test-SameDirectory $TargetDir $expectedSamples)) {
            throw "Clip/follow-up audio for a live project must be written to '$expectedSamples', not '$TargetDir'. Use -AllowUnsafeOutputDir only for isolated debugging."
        }
        return
    }

    if ((Test-SameDirectory $TargetDir $expectedFull) -or 
        (Test-SameDirectory $TargetDir $expectedSourceMirror) -or 
        $TargetDir.StartsWith($expectedLive, [StringComparison]::OrdinalIgnoreCase)) {
        return
    }

    throw "Full/source audio for a live project must be written to '$expectedFull', '$expectedSourceMirror' or under '$expectedLive', not '$TargetDir'. Use -AllowUnsafeOutputDir only for isolated debugging."
}

function Resolve-DefaultOutputDir {
    param(
        [string]$Source,
        [Nullable[double]]$StartSeconds
    )

    $sourceDir = Split-Path -Parent $Source
    $projectRoot = Find-LiveProjectRoot $sourceDir
    if (-not [string]::IsNullOrWhiteSpace($projectRoot)) {
        if ($null -eq $StartSeconds) {
            return (Join-Path $projectRoot "音频")
        }
        return (Join-Path $projectRoot "asr-analysis\audio\samples")
    }

    if ($null -eq $StartSeconds) {
        return $sourceDir
    }

    $dirInfo = Get-Item -LiteralPath $sourceDir
    if ($dirInfo.Name -eq "source" -and $dirInfo.Parent.Name -eq "audio" -and $dirInfo.Parent.Parent.Name -eq "asr-analysis") {
        return (Join-Path $dirInfo.Parent.FullName "samples")
    }

    if ($dirInfo.Name -eq "audio" -and $dirInfo.Parent.Name -eq "asr-analysis") {
        return (Join-Path $dirInfo.FullName "samples")
    }

    if ($dirInfo.Name -eq "音频" -or $dirInfo.Name -eq "audio") {
        return (Join-Path $dirInfo.Parent.FullName "asr-analysis\audio\samples")
    }

    return $sourceDir
}

function Invoke-SelfCheck {
    $root = Join-Path ([IO.Path]::GetTempPath()) ("live-audio-processing-" + [guid]::NewGuid().ToString("N"))
    try {
        $project = Join-Path $root "live\demo"
        $sourceDir = Join-Path $project "source"
        [void](New-Item -ItemType Directory -Path $sourceDir -Force)
        [void](New-Item -ItemType Directory -Path (Join-Path $project "歌词") -Force)
        Set-Content -LiteralPath (Join-Path $project "README.md") -Value "# demo" -Encoding UTF8
        $source = Join-Path $sourceDir "concert.mkv"
        Set-Content -LiteralPath $source -Value "test" -Encoding UTF8

        $full = Resolve-DefaultOutputDir -Source $source -StartSeconds $null
        $clip = Resolve-DefaultOutputDir -Source $source -StartSeconds 1.0
        if (-not (Test-SameDirectory $full (Join-Path $project "音频"))) {
            throw "Self-check failed: live full-audio default was '$full'."
        }
        if (-not (Test-SameDirectory $clip (Join-Path $project "asr-analysis\audio\samples"))) {
            throw "Self-check failed: live clip default was '$clip'."
        }

        $outsideDir = Join-Path $root "outside"
        [void](New-Item -ItemType Directory -Path $outsideDir -Force)
        $outside = Join-Path $outsideDir "concert.mkv"
        Set-Content -LiteralPath $outside -Value "test" -Encoding UTF8
        if (-not (Test-SameDirectory (Resolve-DefaultOutputDir -Source $outside -StartSeconds $null) $outsideDir)) {
            throw "Self-check failed: non-project full audio should default beside its source."
        }
        if (-not (Test-SameDirectory (Resolve-DefaultOutputDir -Source $outside -StartSeconds 1.0) $outsideDir)) {
            throw "Self-check failed: non-project clips should default beside their source unless -OutputDir is supplied."
        }
    }
    finally {
        if (Test-Path -LiteralPath $root) {
            [IO.Directory]::Delete($root, $true)
        }
    }

    Write-Host "Self-check: ok"
}

function Invoke-LiveProjectLayoutValidation {
    param([string]$ProjectRoot)

    if ([string]::IsNullOrWhiteSpace($ProjectRoot) -or $SkipLayoutValidation) {
        return
    }

    $validator = Join-Path $workspaceRoot ".agents\skills\ja-zh-live-asr-analysis\scripts\validate_project_layout.py"
    if (-not (Test-Path -LiteralPath $validator -PathType Leaf)) {
        return
    }

    $python = Get-Command python -ErrorAction SilentlyContinue
    if ($null -eq $python) {
        $python = Get-Command python.exe -ErrorAction SilentlyContinue
    }
    if ($null -eq $python) {
        Write-Warning "python was not found; skipped layout validation for $ProjectRoot"
        return
    }

    $reportDir = Join-Path $ProjectRoot "asr-analysis\reports\layout"
    if (-not (Test-Path -LiteralPath $reportDir)) {
        New-Item -ItemType Directory -Path $reportDir | Out-Null
    }
    $report = Join-Path $reportDir "project-layout.validation.json"
    Write-Host "Layout: validating $ProjectRoot"
    $oldPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $layoutOutput = & $python.Source $validator --project $ProjectRoot --write-json $report 2>&1 | ForEach-Object { $_.ToString() }
        $layoutExitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $oldPreference
    }
    if ($layoutExitCode -ne 0) {
        throw "Project layout validation failed after audio extraction. See $report. $($layoutOutput -join ' ')"
    }
}

if ($SelfCheck) {
    Invoke-SelfCheck
    exit 0
}

if ($null -eq $InputPath -or $InputPath.Count -eq 0) {
    throw "Drag one or more media files onto the BAT, or pass paths to this script."
}

$scriptRoot = $PSScriptRoot
$workspaceRoot = (Resolve-Path -LiteralPath (Join-Path $scriptRoot "..\..\..\..")).ProviderPath
$ffmpeg = Resolve-Tool "ffmpeg.exe" @(
    (Join-Path $workspaceRoot "ffmpeg\bin\ffmpeg.exe"),
    "%LOCALAPPDATA%\VideoCaptioner\resource\bin\ffmpeg.exe",
    "%LOCALAPPDATA%\VideoCaptioner\resource\bin\Faster-Whisper-XXL\ffmpeg.exe"
)

if ($null -eq $ffmpeg) {
    throw "ffmpeg.exe was not found. Install ffmpeg, add it to PATH, or place it in '$workspaceRoot\ffmpeg\bin\ffmpeg.exe'."
}

$startSeconds = Convert-TimecodeToSeconds $Start
$endSeconds = Convert-TimecodeToSeconds $End
$durationSeconds = Convert-TimecodeToSeconds $Duration

if ($null -ne $endSeconds -and $null -eq $startSeconds) {
    throw "-End requires -Start."
}
if ($null -ne $endSeconds -and $null -ne $durationSeconds) {
    throw "Use either -End or -Duration, not both."
}
if ($null -ne $endSeconds -and $endSeconds -le $startSeconds) {
    throw "-End must be later than -Start."
}
if ($null -ne $durationSeconds -and $durationSeconds -le 0) {
    throw "-Duration must be greater than zero."
}

$validatedProjects = New-Object 'System.Collections.Generic.HashSet[string]' -ArgumentList ([StringComparer]::OrdinalIgnoreCase)

foreach ($input in $InputPath) {
    $source = (Resolve-Path -LiteralPath $input).ProviderPath
    $targetDir = if ([string]::IsNullOrWhiteSpace($OutputDir)) {
        Resolve-DefaultOutputDir -Source $source -StartSeconds $startSeconds
    }
    else {
        $OutputDir
    }
    $projectRoot = Find-LiveProjectRootFromPath $source
    if ([string]::IsNullOrWhiteSpace($projectRoot)) {
        $projectRoot = Find-LiveProjectRootFromPath $targetDir
    }
    Assert-LiveAudioOutputDir $projectRoot $targetDir ($null -ne $startSeconds) $AllowUnsafeOutputDir.IsPresent
    if (-not (Test-Path -LiteralPath $targetDir)) {
        New-Item -ItemType Directory -Path $targetDir | Out-Null
    }
    $targetDir = (Resolve-Path -LiteralPath $targetDir).ProviderPath
    if (-not [string]::IsNullOrWhiteSpace($projectRoot)) {
        [void]$validatedProjects.Add($projectRoot)
    }

    $paths = Get-OutputPaths $source $targetDir $startSeconds $endSeconds $durationSeconds
    if (Test-Path -LiteralPath $paths.Flac) {
        $missingSidecars = @($paths.Json, $paths.Log) | Where-Object { -not (Test-Path -LiteralPath $_ -PathType Leaf) }
        if ($missingSidecars.Count -gt 0) {
            throw "Output audio exists but its timeline evidence is incomplete: $($missingSidecars -join ', '). Move the incomplete group to quarantine or remove it before regenerating."
        }
        Write-Host "Output audio already exists: $($paths.Flac)"
        Write-Host "Timeline JSON/log sidecars also exist. Skipping extraction."
        Write-Host ""
        continue
    }
    $expectedDuration = $null
    $timelineOffset = 0.0
    $mode = "full"

    $ffArgs = @("-hide_banner", "-y", "-nostdin")
    if ($null -eq $startSeconds) {
        $ffArgs += @("-copyts", "-start_at_zero")
    }

    $ffArgs += @("-i", $source)

    if ($null -ne $startSeconds) {
        $mode = "clip"
        $timelineOffset = $startSeconds
        $ffArgs += @("-ss", (Format-SecondsForFfmpeg $startSeconds))
        if ($null -ne $endSeconds) {
            $expectedDuration = $endSeconds - $startSeconds
            $ffArgs += @("-t", (Format-SecondsForFfmpeg $expectedDuration))
        }
        elseif ($null -ne $durationSeconds) {
            $expectedDuration = $durationSeconds
            $ffArgs += @("-t", (Format-SecondsForFfmpeg $durationSeconds))
        }
    }

    $ffArgs += @(
        "-map", "0:a:0",
        "-vn", "-sn", "-dn",
        "-af", "aresample=async=1:first_pts=0",
        "-c:a", "flac",
        "-compression_level", "12",
        "-map_metadata", "0",
        $paths.Flac
    )

    Write-Host "Source : $source"
    Write-Host "Output : $($paths.Flac)"
    Write-Host "ffmpeg: $ffmpeg"

    $oldPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $logOutput = & $ffmpeg @ffArgs 2>&1 | ForEach-Object { $_.ToString() }
        $exitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $oldPreference
    }

    $logOutput | Set-Content -LiteralPath $paths.Log -Encoding UTF8

    if ($exitCode -ne 0) {
        throw "ffmpeg failed with exit code $exitCode. See log: $($paths.Log)"
    }

    $inputDuration = Get-MediaDurationSeconds $ffmpeg $source
    $outputDuration = Get-MediaDurationSeconds $ffmpeg $paths.Flac
    if ($null -eq $expectedDuration -and $null -ne $inputDuration) {
        $expectedDuration = $inputDuration
    }

    $warnings = New-Object System.Collections.Generic.List[string]
    $durationDelta = $null
    if ($null -ne $expectedDuration -and $null -ne $outputDuration) {
        $durationDelta = [Math]::Round(($outputDuration - $expectedDuration), 3)
        if ([Math]::Abs($durationDelta) -gt $WarnDeltaSeconds) {
            $warnings.Add("Output duration differs from expected duration by $durationDelta seconds.")
        }
    }

    $status = if ($warnings.Count -eq 0) { "ok" } else { "warning" }
    $record = [ordered]@{
        status = $status
        mode = $mode
        source = $source
        output_flac = $paths.Flac
        ffmpeg_log = $paths.Log
        generated_at = (Get-Date).ToString("o")
        ffmpeg = $ffmpeg
        codec = "flac"
        compression_level = 12
        audio_filter = "aresample=async=1:first_pts=0"
        timestamp_policy = if ($mode -eq "full") { "copyts + start_at_zero + pad_or_trim_first_audio_pts_to_zero" } else { "accurate_clip_extract; add timeline_offset_seconds to ASR timestamps" }
        timeline_offset_seconds = [Math]::Round($timelineOffset, 3)
        requested_start = $Start
        requested_end = $End
        requested_duration = $Duration
        input_duration_seconds = $inputDuration
        expected_output_duration_seconds = $expectedDuration
        output_duration_seconds = $outputDuration
        duration_delta_seconds = $durationDelta
        warning_threshold_seconds = $WarnDeltaSeconds
        warnings = @($warnings)
        ffmpeg_args = @($ffArgs)
    }

    $record | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $paths.Json -Encoding UTF8

    Write-Host "JSON   : $($paths.Json)"
    Write-Host "Log    : $($paths.Log)"
    if ($status -eq "warning") {
        Write-Warning ($warnings -join " ")
    }
    else {
        Write-Host "Status : ok"
    }
    Write-Host ""
}

foreach ($projectRoot in $validatedProjects) {
    Invoke-LiveProjectLayoutValidation $projectRoot
}
