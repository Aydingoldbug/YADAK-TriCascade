#requires -Version 5.1
<#
.SYNOPSIS
Runs the real-OCR metric test and the six-image real benchmark, then compares
the new results with the accepted baseline. It never edits source files,
thresholds or Git history.

.DESCRIPTION
Steps:
  1. Guard: safety thresholds must still equal the accepted values.
  2. Build the metric fixture (only if phase2-fixture is missing).
  3. Run cascade.py --strict-metric on the metric fixture (real OCR).
  4. Run regression_runner.py for synthetic_table with seeds 42,1337,2026 and repeat 2.
  5. Run real_bench.py on six real images plus the negative control.
  6. Compare every result with the accepted baseline (phase3-real\summary.json).
  7. Re-audit accepted baseline folders offline, when they exist.
  8. Confirm that no *.py file changed during the run.

Exit code 0 means all checks passed (WARN and SKIP do not fail the run).
Nothing is committed or pushed.

.EXAMPLE
.\verify-release.ps1 -RealImages 'D:\yadak\pic test'
#>
[CmdletBinding()]
param(
    [string]$Python = '',
    [Parameter(Mandatory = $true)][string]$RealImages,
    [string]$Negative = '',
    [string]$OcrEnv = '',
    [string]$Baseline = '',
    [string]$WorkDir = ''
)

$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
Set-Location -LiteralPath $Root

$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
if (-not $WorkDir) { $WorkDir = Join-Path $Root "verification-$stamp" }
$WorkDir = [System.IO.Path]::GetFullPath($WorkDir)
if (Test-Path -LiteralPath $WorkDir) { throw "WorkDir already exists: $WorkDir" }
New-Item -ItemType Directory -Path $WorkDir | Out-Null

$script:Checks = New-Object System.Collections.ArrayList

function Add-Check {
    param([string]$Group, [string]$Name, [string]$Result, [string]$Detail = '')
    [void]$script:Checks.Add([pscustomobject]@{ Group = $Group; Name = $Name; Result = $Result; Detail = $Detail })
    $suffix = ''
    if ($Detail) { $suffix = " - $Detail" }
    Write-Host ("[{0}] {1}: {2}{3}" -f $Result, $Group, $Name, $suffix)
}

function Write-TextFile {
    param([string]$Path, [string]$Text)
    [System.IO.File]::WriteAllText($Path, $Text, (New-Object System.Text.UTF8Encoding($false)))
}

function Read-JsonFile {
    param([string]$Path)
    # File.ReadAllText detects UTF-8 and UTF-16 BOMs in Windows PowerShell 5.1.
    return ([System.IO.File]::ReadAllText($Path) | ConvertFrom-Json)
}

function Resolve-ProjectPath {
    param([string]$Base, [string]$Path)
    # Manifest entries may be relative to the project root or absolute paths.
    if ([System.IO.Path]::IsPathRooted($Path)) { return [System.IO.Path]::GetFullPath($Path) }
    return [System.IO.Path]::GetFullPath((Join-Path $Base $Path))
}

function Get-FailedCases {
    param($Report)
    $cases = @()
    if ($null -ne $Report -and $Report.PSObject.Properties['cases']) { $cases = @($Report.cases) }
    $bad = @($cases | Where-Object {
        $_ -and ($_.verdict -eq 'FAIL' -or @($_.issues | Where-Object { $_ }).Count -gt 0)
    })
    return [pscustomobject]@{ Cases = $cases; Bad = $bad }
}

function Write-Summary {
    $fails = @($script:Checks | Where-Object { $_.Result -eq 'FAIL' })
    $warns = @($script:Checks | Where-Object { $_.Result -eq 'WARN' })
    $verdict = 'PASS'
    if ($fails.Count -gt 0) { $verdict = 'FAIL' }
    elseif ($warns.Count -gt 0) { $verdict = 'PASS_WITH_WARNINGS' }
    $summary = [pscustomobject][ordered]@{
        verdict      = $verdict
        created      = (Get-Date).ToString('s')
        root         = $Root
        work_dir     = $WorkDir
        python       = $Python
        real_images  = $RealImages
        negative     = $Negative
        ocr_env      = $OcrEnv
        baseline     = $Baseline
        fail_count   = $fails.Count
        warn_count   = $warns.Count
        checks       = @($script:Checks)
    }
    Write-TextFile (Join-Path $WorkDir 'verification-summary.json') ($summary | ConvertTo-Json -Depth 8)
    $lines = New-Object System.Collections.ArrayList
    [void]$lines.Add('# Verification summary')
    [void]$lines.Add('')
    [void]$lines.Add("- Verdict: **$verdict**")
    [void]$lines.Add("- Created: $($summary.created)")
    [void]$lines.Add("- Real images: $RealImages")
    [void]$lines.Add("- Negative control: $Negative")
    [void]$lines.Add("- OCR environment: $OcrEnv")
    [void]$lines.Add("- Accepted baseline: $Baseline")
    [void]$lines.Add("- Work folder: $WorkDir")
    [void]$lines.Add('')
    [void]$lines.Add('| Group | Check | Result | Detail |')
    [void]$lines.Add('|---|---|---|---|')
    foreach ($c in $script:Checks) {
        $group = ($c.Group -replace '\|', '/')
        $name = ($c.Name -replace '\|', '/')
        $detail = (($c.Detail -replace '\|', '/') -replace "`r?`n", ' ')
        [void]$lines.Add(('| {0} | {1} | {2} | {3} |' -f $group, $name, $c.Result, $detail))
    }
    Write-TextFile (Join-Path $WorkDir 'verification-summary.md') (($lines -join "`r`n") + "`r`n")
    Write-Host ''
    Write-Host "VERDICT: $verdict"
    Write-Host "Summary: $(Join-Path $WorkDir 'verification-summary.md')"
}

function Stop-Verification {
    param([string]$Message)
    Add-Check 'Setup' 'precondition' 'FAIL' $Message
    Write-Summary
    exit 1
}

function ConvertTo-QuotedArg {
    param([string]$Value)
    $escaped = $Value -replace '(\\*)"', '$1$1\"'
    $escaped = $escaped -replace '(\\+)$', '$1$1'
    return '"' + $escaped + '"'
}

function Invoke-PythonStep {
    param([string]$Label, [string[]]$Arguments)
    $stdout = Join-Path $WorkDir ($Label + '.stdout.log')
    $stderr = Join-Path $WorkDir ($Label + '.stderr.log')
    $quoted = @($Arguments | ForEach-Object { ConvertTo-QuotedArg $_.ToString() })
    $argLine = ($quoted -join ' ')
    Write-Host ''
    Write-Host "RUN $Label (output goes to log files; this can take several minutes)"
    try {
        $process = Start-Process -FilePath $Python -ArgumentList $argLine -NoNewWindow -Wait -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
        $code = $process.ExitCode
    }
    catch {
        Add-Check 'Run' $Label 'FAIL' ('could not start Python: ' + $_.Exception.Message)
        return 1
    }
    foreach ($file in @($stdout, $stderr)) {
        if ((Test-Path -LiteralPath $file) -and ((Get-Item -LiteralPath $file).Length -gt 0)) {
            Get-Content -LiteralPath $file -Encoding UTF8 | ForEach-Object { Write-Host ("  " + $_) }
        }
    }
    Write-Host "$Label exit code: $code"
    return $code
}

function Get-SourceHashes {
    $map = @{}
    Get-ChildItem -LiteralPath $Root -Recurse -File -Filter '*.py' |
        Where-Object { $_.FullName -notmatch '[\\/]__pycache__[\\/]' } |
        Sort-Object FullName |
        ForEach-Object {
            $relative = $_.FullName.Substring($Root.Length).TrimStart('\', '/')
            $map[$relative] = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash
        }
    return $map
}

Write-Host "YADAK release verification"
Write-Host "Project root : $Root"
Write-Host "Work folder  : $WorkDir"

# ---------------------------------------------------------------- preconditions
if (-not $Python) {
    $pythonCandidates = New-Object System.Collections.ArrayList
    if ($env:YADAK_PYTHON) { [void]$pythonCandidates.Add($env:YADAK_PYTHON) }
    [void]$pythonCandidates.Add((Join-Path (Join-Path $Root '.venv') 'Scripts\python.exe'))
    [void]$pythonCandidates.Add('D:\nextgo\PaddleOCR-test\.venv\Scripts\python.exe')
    foreach ($candidate in $pythonCandidates) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) { $Python = $candidate; break }
    }
    if (-not $Python) {
        $command = Get-Command 'python.exe' -ErrorAction SilentlyContinue
        if (-not $command) { $command = Get-Command 'python' -ErrorAction SilentlyContinue }
        if ($command) { $Python = $command.Source }
    }
    if (-not $Python) {
        Stop-Verification "Python interpreter not found. Pass -Python with the full path to python.exe (for example D:\nextgo\PaddleOCR-test\.venv\Scripts\python.exe)."
    }
}
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    Stop-Verification "Python interpreter not found: $Python. Pass -Python with the correct path."
}
$Python = [System.IO.Path]::GetFullPath($Python)
if (-not (Test-Path -LiteralPath $RealImages -PathType Container)) {
    Stop-Verification "Real image folder not found: $RealImages"
}
$RealImages = [System.IO.Path]::GetFullPath($RealImages).TrimEnd('\')
$imageExtensions = @('.jpg', '.jpeg', '.png', '.webp')
$realFiles = @(Get-ChildItem -LiteralPath $RealImages -File | Where-Object { $imageExtensions -contains $_.Extension.ToLowerInvariant() })
if ($realFiles.Count -ne 6) {
    Stop-Verification "Expected exactly six real images in $RealImages, found $($realFiles.Count). real_bench.py needs exactly six image files."
}
if (-not $Negative) { $Negative = Join-Path (Join-Path $Root 'fixtures') 'negative_control.png' }
if (-not (Test-Path -LiteralPath $Negative -PathType Leaf)) {
    Stop-Verification "Negative control image not found: $Negative. Pass -Negative with an image that must stay diagnostic-only."
}
$Negative = [System.IO.Path]::GetFullPath($Negative)
if (-not $Baseline) { $Baseline = Join-Path (Join-Path $Root 'phase3-real') 'summary.json' }
if (Test-Path -LiteralPath $Baseline -PathType Container) { $Baseline = Join-Path $Baseline 'summary.json' }
if (-not (Test-Path -LiteralPath $Baseline -PathType Leaf)) {
    Stop-Verification "Accepted baseline summary not found: $Baseline. Pass -Baseline with the accepted phase3-real\summary.json file."
}
$Baseline = [System.IO.Path]::GetFullPath($Baseline)
try {
    $baselineProbe = Read-JsonFile $Baseline
}
catch {
    Stop-Verification "Accepted baseline is not valid JSON: $Baseline ($($_.Exception.Message))"
}
if ($null -eq $baselineProbe) {
    Stop-Verification "Accepted baseline is empty or null: $Baseline"
}
if ($baselineProbe -is [System.Array]) {
    if ($baselineProbe.Count -eq 0) { Stop-Verification "Accepted baseline JSON list is empty: $Baseline" }
    $baselineShape = "JSON list, $($baselineProbe.Count) row(s)"
}
else {
    $baselineKeys = @($baselineProbe.PSObject.Properties | ForEach-Object { $_.Name })
    $rowHints = @('status', 'output_mode', 'safety', 'safety_invariants', 'final_metrics')
    $wrapperKey = ''
    foreach ($key in @('rows', 'results', 'cases', 'images', 'summary', 'items')) {
        $prop = $baselineProbe.PSObject.Properties[$key]
        if ($null -ne $prop -and $prop.Value -is [System.Array]) { $wrapperKey = $key; break }
    }
    $hintFound = @($baselineKeys | Where-Object { $rowHints -contains $_ }).Count -gt 0
    $keyedFound = $false
    if (-not $wrapperKey -and -not $hintFound) {
        $props = @($baselineProbe.PSObject.Properties)
        if ($props.Count -gt 0) {
            $rowLike = @($props | Where-Object {
                $value = $_.Value
                $null -ne $value -and @($rowHints | Where-Object { $null -ne $value.PSObject.Properties[$_] }).Count -gt 0
            })
            $keyedFound = ($rowLike.Count -eq $props.Count)
        }
    }
    if ($wrapperKey) { $baselineShape = "JSON object with $wrapperKey list ($($baselineProbe.PSObject.Properties[$wrapperKey].Value.Count) row(s))" }
    elseif ($hintFound) { $baselineShape = 'single JSON object (one row)' }
    elseif ($keyedFound) { $baselineShape = "JSON object keyed by row id ($($baselineKeys.Count) rows)" }
    else {
        Stop-Verification "Accepted baseline JSON format is not supported: $Baseline. Top-level keys: $(($baselineKeys | Select-Object -First 10) -join ', '). Expected a JSON list like real_bench.py summary.json, an object with a rows/results/cases list, or an object keyed by row id."
    }
}

if (-not $OcrEnv) {
    if ($env:YADAK_OCR_ENV) { $OcrEnv = $env:YADAK_OCR_ENV }
    elseif (Test-Path -LiteralPath (Join-Path $Root 'models') -PathType Container) { $OcrEnv = $Root }
    elseif (Test-Path -LiteralPath 'D:\nextgo\PaddleOCR-test\models' -PathType Container) { $OcrEnv = 'D:\nextgo\PaddleOCR-test' }
    else { $OcrEnv = $Root }
}
$OcrEnv = $OcrEnv.TrimEnd('\')
if (-not (Test-Path -LiteralPath (Join-Path $OcrEnv 'models') -PathType Container)) {
    Add-Check 'Setup' 'local OCR models folder' 'WARN' "No models folder under $OcrEnv. Set -OcrEnv to the folder that contains models\PP-OCRv5_mobile_det_infer and models\arabic_PP-OCRv5_mobile_rec_infer."
}
else {
    Add-Check 'Setup' 'local OCR models folder' 'PASS' (Join-Path $OcrEnv 'models')
}
$env:YADAK_OCR_ENV = $OcrEnv
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK = 'True'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
Add-Check 'Setup' 'interpreter' 'PASS' $Python
Add-Check 'Setup' 'real images' 'PASS' ("6 images in " + $RealImages)
Add-Check 'Setup' 'accepted baseline' 'PASS' ("$Baseline ($baselineShape)")

$hashBefore = Get-SourceHashes

# ---------------------------------------------------------------- fixture
$fixtureDir = Join-Path $Root 'phase2-fixture'
$fixtureImage = Join-Path $fixtureDir 'perspective.png'
$fixtureTruth = Join-Path $fixtureDir 'ground_truth.json'
if ((Test-Path -LiteralPath $fixtureImage -PathType Leaf) -and (Test-Path -LiteralPath $fixtureTruth -PathType Leaf)) {
    Add-Check 'Metric test' 'metric fixture' 'PASS' "using existing $fixtureDir"
}
else {
    $code = Invoke-PythonStep 'make_metric_fixture' @((Join-Path $Root 'make_metric_fixture.py'), $fixtureDir)
    if ($code -eq 0 -and (Test-Path -LiteralPath $fixtureImage) -and (Test-Path -LiteralPath $fixtureTruth)) {
        Add-Check 'Metric test' 'metric fixture' 'PASS' "generated in $fixtureDir"
    }
    else {
        Add-Check 'Metric test' 'metric fixture' 'FAIL' "make_metric_fixture.py exit code $code"
    }
}

# ---------------------------------------------------------------- metric test with real OCR
$metricOutput = Join-Path $WorkDir 'metric-output'
$code = Invoke-PythonStep 'metric_strict' @(
    (Join-Path $Root 'cascade.py'), $fixtureImage, $metricOutput,
    '--strict-metric', '--experience-db', (Join-Path $WorkDir 'metric-experience.sqlite')
)
if ($code -eq 0) { Add-Check 'Metric test' 'cascade --strict-metric exit code' 'PASS' 'exit code 0' }
else { Add-Check 'Metric test' 'cascade --strict-metric exit code' 'FAIL' "exit code $code (see metric_strict logs)" }

# Seed and repeat stability for the metric route.
$metricRegressionDir = Join-Path $WorkDir 'regression-metric'
$code = Invoke-PythonStep 'regression_metric' @(
    (Join-Path $Root 'regression_runner.py'), '--cases', 'synthetic_table',
    '--out', $metricRegressionDir, '--seeds', '42,1337,2026', '--repeat', '2'
)
$metricRegressionReport = Join-Path $metricRegressionDir 'regression_report.json'
if ($code -eq 0 -and (Test-Path -LiteralPath $metricRegressionReport -PathType Leaf)) {
    $parsed = Get-FailedCases (Read-JsonFile $metricRegressionReport)
    if ($parsed.Cases.Count -eq 0) {
        Add-Check 'Metric test' 'seed/repeat stability (synthetic_table)' 'FAIL' 'regression_report.json has no cases'
    }
    elseif ($parsed.Bad.Count -eq 0) {
        $verdicts = @($parsed.Cases | ForEach-Object { "$($_.id)=$($_.verdict)" }) -join ', '
        Add-Check 'Metric test' 'seed/repeat stability (synthetic_table)' 'PASS' ("3 seeds x 2 repeats; " + $verdicts)
    }
    else {
        Add-Check 'Metric test' 'seed/repeat stability (synthetic_table)' 'FAIL' (($parsed.Bad | ForEach-Object { "$($_.id): " + (@($_.issues | Where-Object { $_ }) -join '; ') }) -join ' | ')
    }
}
else {
    Add-Check 'Metric test' 'seed/repeat stability (synthetic_table)' 'FAIL' "regression_runner exit code $code or missing regression_report.json"
}

# ---------------------------------------------------------------- six-image regression
$realOutput = Join-Path $WorkDir 'real-bench'
$code = Invoke-PythonStep 'real_bench' @(
    (Join-Path $Root 'real_bench.py'), $RealImages, $Negative, $realOutput
)
if ($code -eq 0) { Add-Check 'Six-image regression' 'real_bench.py exit code' 'PASS' 'exit code 0' }
else { Add-Check 'Six-image regression' 'real_bench.py exit code' 'FAIL' "exit code $code (see real_bench logs)" }

# ---------------------------------------------------------------- offline audit of accepted baselines
$manifestPath = Join-Path $Root 'regression_cases.json'
$offlineReady = $false
$missing = New-Object System.Collections.ArrayList
if (Test-Path -LiteralPath $manifestPath -PathType Leaf) {
    try {
        $manifest = Read-JsonFile $manifestPath
        foreach ($case in @($manifest.cases)) {
            $imagePath = Resolve-ProjectPath $Root $case.image
            $baselinePath = Resolve-ProjectPath $Root $case.baseline
            if (-not (Test-Path -LiteralPath $imagePath -PathType Leaf)) { [void]$missing.Add($case.image) }
            if (-not (Test-Path -LiteralPath $baselinePath -PathType Container)) { [void]$missing.Add($case.baseline) }
        }
        $offlineReady = ($missing.Count -eq 0)
    }
    catch {
        [void]$missing.Add('regression_cases.json parse error: ' + $_.Exception.Message)
    }
}
else {
    [void]$missing.Add('regression_cases.json')
}
if ($offlineReady) {
    $offlineDir = Join-Path $WorkDir 'audit-offline'
    $code = Invoke-PythonStep 'audit_offline' @((Join-Path $Root 'regression_runner.py'), '--offline', '--out', $offlineDir)
    $offlineReport = Join-Path $offlineDir 'regression_report.json'
    if ($code -eq 0 -and (Test-Path -LiteralPath $offlineReport -PathType Leaf)) {
        $parsed = Get-FailedCases (Read-JsonFile $offlineReport)
        if ($parsed.Cases.Count -eq 0) {
            Add-Check 'Regression audit' 'accepted baselines pass current thresholds' 'FAIL' 'regression_report.json has no cases'
        }
        elseif ($parsed.Bad.Count -eq 0) {
            Add-Check 'Regression audit' 'accepted baselines pass current thresholds' 'PASS' (($parsed.Cases | ForEach-Object { "$($_.id)=$($_.verdict)" }) -join ', ')
        }
        else {
            Add-Check 'Regression audit' 'accepted baselines pass current thresholds' 'FAIL' (($parsed.Bad | ForEach-Object { "$($_.id): " + (@($_.issues | Where-Object { $_ }) -join '; ') }) -join ' | ')
        }
    }
    else {
        Add-Check 'Regression audit' 'accepted baselines pass current thresholds' 'FAIL' "regression_runner --offline exit code $code"
    }
}
else {
    Add-Check 'Regression audit' 'accepted baselines pass current thresholds' 'SKIP' ("missing local baseline files or folders: " + (($missing | Select-Object -First 10) -join ', '))
}

# ---------------------------------------------------------------- threshold guard and comparison with accepted version
$helperPath = Join-Path $WorkDir 'compare_results.py'
$comparisonPath = Join-Path $WorkDir 'comparison.json'
$compareScript = @'
import argparse
import json
import sys
from pathlib import Path

ACCEPTED = {"RECTIFIED_VISUAL_VALID", "ROLL_ALIGNED_VISUAL_VALID", "METRIC_RECTIFIED"}
EXPECTED_THRESHOLDS = {
    "horizontal_angle_median": ("max", .5, True),
    "horizontal_angle_std": ("max", 1., True),
    "vertical_angle_median": ("max", .5, True),
    "vertical_angle_std": ("max", 1., True),
    "horizontal_spacing_difference_ratio": ("max", .02, False),
    "min_ink_margin_px": ("min", 12., False),
    "ink_coverage_retained": ("min", .995, False),
    "sharpness_roi_ratio": ("min", .95, False),
    "source_laplacian_variance": ("min", 50., True),
}
GUARD_STRINGS = [
    "if fraction > .12:",
    'if result["ink_coverage_retained"] < .995:',
    "if value < 12 - 1e-7:",
    "condition > 10",
]
IGNORE = {"source", "image", "report_sha256", "image_sha256", "report_identical", "image_identical", "source_sha256"}
ROW_HINTS = ("status", "output_mode", "safety", "safety_invariants", "final_metrics")
WRAPPER_KEYS = ("rows", "results", "cases", "images", "summary", "items")


def canon(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def load(path):
    data = Path(path).read_bytes()
    if data.startswith(b"\xff\xfe") or data.startswith(b"\xfe\xff"):
        return json.loads(data.decode("utf-16"))
    if data.startswith(b"\xef\xbb\xbf"):
        return json.loads(data.decode("utf-8-sig"))
    if b"\x00" in data[:64]:
        return json.loads(data.decode("utf-16-le"))
    try:
        return json.loads(data.decode("utf-8"))
    except UnicodeDecodeError:
        return json.loads(data.decode("cp1256"))


def extract_rows(payload):
    if isinstance(payload, list):
        rows, description = payload, "JSON list"
    elif isinstance(payload, dict):
        for key in WRAPPER_KEYS:
            if isinstance(payload.get(key), list):
                rows, description = payload[key], f"JSON object with '{key}' list"
                break
        else:
            if any(hint in payload for hint in ROW_HINTS):
                rows, description = [payload], "single JSON object (one row)"
            elif payload and all(isinstance(value, dict) for value in payload.values()) and any(
                    any(hint in value for hint in ROW_HINTS) for value in payload.values()):
                rows = []
                for key, value in payload.items():
                    row = dict(value)
                    row.setdefault("id", key)
                    rows.append(row)
                description = "JSON object keyed by row id"
            else:
                keys = ", ".join(sorted(str(key) for key in payload)[:12]) or "empty"
                raise ValueError(f"unsupported JSON object layout; top-level keys: {keys}")
    else:
        raise ValueError(f"unsupported JSON top-level type: {type(payload).__name__}")
    if not rows:
        raise ValueError("baseline has no rows")
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("baseline rows must be JSON objects")
    return rows, description


def normalize_baseline_row(row):
    normalized = dict(row)
    if "safety" not in normalized and "safety_invariants" in normalized:
        normalized["safety"] = normalized.pop("safety_invariants")
    if "metric" not in normalized and isinstance(normalized.get("metric_identifiability"), dict):
        normalized["metric"] = normalized.pop("metric_identifiability").get("status")
    if normalized.get("id") is None and normalized.get("source") is not None:
        normalized["id"] = Path(str(normalized["source"])).stem
    return normalized


def same_source_name(value):
    return Path(str(value)).name if value is not None else None


def match_rows(baseline_rows, new_rows):
    pairs, used, remaining = [], set(), []
    for accepted in baseline_rows:
        rid = accepted.get("id")
        current = next((row for row in new_rows if str(row.get("id")) == str(rid) and id(row) not in used), None)
        if current is not None:
            pairs.append((accepted, current))
            used.add(id(current))
        else:
            remaining.append(accepted)
    leftover_baseline = []
    for accepted in remaining:
        current = None
        source = same_source_name(accepted.get("source"))
        if source:
            candidates = [row for row in new_rows if same_source_name(row.get("source")) == source and id(row) not in used]
            if len(candidates) == 1:
                current = candidates[0]
        if current is not None:
            pairs.append((accepted, current))
            used.add(id(current))
        else:
            leftover_baseline.append(accepted)
    leftover_new = [row for row in new_rows if id(row) not in used]
    return pairs, leftover_baseline, leftover_new


def compare_values(prefix, accepted, current, diffs, extras):
    if isinstance(accepted, dict) and isinstance(current, dict):
        for key in sorted(accepted):
            sub_prefix = f"{prefix}.{key}" if prefix else key
            if key not in current:
                diffs.append(f"{sub_prefix}: missing in new summary (accepted={str(accepted[key])[:90]})")
            else:
                compare_values(sub_prefix, accepted[key], current[key], diffs, extras)
        for key in sorted(set(current) - set(accepted)):
            extras.append(f"{prefix}.{key}" if prefix else key)
        return
    if canon(accepted) != canon(current):
        diffs.append(f"{prefix}: accepted={str(accepted)[:90]} new={str(current)[:90]}")


def compare_row(accepted, current):
    diffs, extras = [], []
    for key in sorted(accepted):
        if key in IGNORE:
            continue
        if key not in current:
            diffs.append(f"{key}: missing in new summary (accepted={str(accepted.get(key))[:90]})")
            continue
        compare_values(key, accepted.get(key), current.get(key), diffs, extras)
    for key in sorted(set(current) - set(accepted)):
        if key not in IGNORE:
            extras.append(key)
    return diffs, extras


class Report:
    def __init__(self):
        self.checks = []

    def add(self, group, name, result, detail=""):
        self.checks.append({"group": group, "name": name, "result": result, "detail": str(detail)})

    def passed(self):
        return not any(check["result"] == "FAIL" for check in self.checks)


def check_thresholds(root, rep):
    sys.path.insert(0, str(root))
    try:
        import regression_runner
        actual = {key: tuple(value) for key, value in regression_runner.THRESHOLDS.items()}
        if actual == EXPECTED_THRESHOLDS:
            rep.add("Safety thresholds", "regression_runner.THRESHOLDS unchanged", "PASS", "all 9 thresholds equal the accepted values")
        else:
            differ = sorted(key for key in set(actual) | set(EXPECTED_THRESHOLDS) if actual.get(key) != EXPECTED_THRESHOLDS.get(key))
            rep.add("Safety thresholds", "regression_runner.THRESHOLDS unchanged", "FAIL", "changed: " + ", ".join(differ))
    except Exception as error:
        rep.add("Safety thresholds", "regression_runner.THRESHOLDS unchanged", "FAIL", f"{type(error).__name__}: {error}")
    try:
        source = (root / "safety_gate.py").read_text(encoding="utf-8-sig")
        missing = [item for item in GUARD_STRINGS if item not in source]
        if missing:
            rep.add("Safety thresholds", "safety_gate.py constants unchanged", "FAIL", "missing guard text: " + "; ".join(missing))
        else:
            rep.add("Safety thresholds", "safety_gate.py constants unchanged", "PASS", "crop 12%, margin 12px, coverage 99.5%, condition 10")
    except Exception as error:
        rep.add("Safety thresholds", "safety_gate.py constants unchanged", "FAIL", f"{type(error).__name__}: {error}")


def check_metric(args, rep):
    path = Path(args.metric_report)
    if not path.is_file():
        rep.add("Metric test", "report.json", "FAIL", f"not found: {path}")
        return
    try:
        report = load(path)
    except Exception as error:
        rep.add("Metric test", "report.json", "FAIL", f"{type(error).__name__}: {error}")
        return

    def expect(name, ok, detail=""):
        rep.add("Metric test", name, "PASS" if ok else "FAIL", detail)

    expect("status is METRIC_RECTIFIED", report.get("status") == "METRIC_RECTIFIED", str(report.get("status")))
    expect("output_mode is RECTIFIED_VALID", report.get("output_mode") == "RECTIFIED_VALID", str(report.get("output_mode")))
    expect("geometry_status is METRIC_RECTIFIED", report.get("geometry_status") == "METRIC_RECTIFIED", str(report.get("geometry_status")))
    expect("aspect_ratio_status is recovered_metric", report.get("aspect_ratio_status") == "recovered_metric", str(report.get("aspect_ratio_status")))
    safety = report.get("safety_invariants") or {}
    expect("safety gate passed", safety.get("passed") is True, str(safety.get("passed")))
    for key in ("clipped_components_count", "dropped_components_count"):
        expect(f"safety {key} is 0", safety.get(key) == 0, str(safety.get(key)))
    ocr_error = report.get("ocr_error")
    expect("OCR error is empty", not ocr_error, "OCR error: " + str(ocr_error) if ocr_error else "no OCR error")
    engines = set(report.get("engine_passed") or [])
    expect("all three engines passed", {"engine_1", "engine_2", "engine_3"} <= engines, "engine_passed = " + ", ".join(sorted(engines)))
    reasons = report.get("rejection_reasons") or {}
    no_reasons = set(reasons) == {"engine_1", "engine_2", "engine_3"} and all(not value for value in reasons.values())
    expect("no rejection reasons", no_reasons, canon(reasons)[:300])
    metric_actions = [item for item in (report.get("attempted_actions") or []) if item.get("method") == "metric"]
    expect("metric action recorded", len(metric_actions) >= 1, f"{len(metric_actions)} metric attempt(s)")
    if metric_actions:
        action = metric_actions[0]
        expect("metric safety passed", action.get("safety_passed") is True)
        action_reasons = action.get("rejection_reasons") or {}
        text_ok = isinstance(action_reasons, dict) and {"engine_1", "engine_2", "engine_3"} <= set(action_reasons) and not any(action_reasons.values())
        expect("text engine accepted metric output", text_ok, canon(action_reasons)[:300])
        metrics = action.get("metrics") or {}
        words = metrics.get("valid_word_count")
        expect("metric valid_word_count >= 10", isinstance(words, (int, float)) and words >= 10, str(words))
        coverage = metrics.get("text_coverage")
        threshold = metrics.get("text_coverage_threshold")
        coverage_ok = isinstance(coverage, (int, float)) and isinstance(threshold, (int, float)) and coverage >= threshold
        expect("metric text coverage meets threshold", coverage_ok, f"text_coverage={coverage} threshold={threshold}")
    gt_path = Path(args.ground_truth)
    if gt_path.is_file():
        try:
            target = load(gt_path)["aspect_ratio_true"]
            actual = (report.get("final_metrics") or {}).get("aspect_ratio")
            if isinstance(actual, (int, float)) and target:
                error = abs(actual / target - 1)
                expect("aspect ratio error < 2%", error < .02, f"{error * 100:.4f}%")
            else:
                expect("aspect ratio error < 2%", False, "aspect ratio missing in report")
        except Exception as error:
            expect("aspect ratio error < 2%", False, f"{type(error).__name__}: {error}")
    else:
        expect("ground truth available", False, f"not found: {gt_path}")
    expect("rectified.png written", Path(args.metric_image).is_file(), str(args.metric_image))


def check_real(args, rep):
    path = Path(args.real_summary)
    if not path.is_file():
        rep.add("Six-image regression", "summary.json", "FAIL", f"not found: {path}")
        return
    try:
        new_rows = load(path)
    except Exception as error:
        rep.add("Six-image regression", "summary.json", "FAIL", f"{type(error).__name__}: {error}")
        return
    if not isinstance(new_rows, list) or len(new_rows) != 7:
        rep.add("Six-image regression", "summary.json has 7 rows", "FAIL", f"found {type(new_rows).__name__} with {len(new_rows) if isinstance(new_rows, list) else '?'} rows")
        return
    rep.add("Six-image regression", "summary.json has 7 rows", "PASS", "6 real images + negative control")
    for row in new_rows:
        rid = row.get("id")
        deterministic = row.get("report_identical") is True and row.get("image_identical") is True
        detail = f"report_identical={row.get('report_identical')} image_identical={row.get('image_identical')}"
        rep.add("Six-image regression", f"{rid}: two repeats identical", "PASS" if deterministic else "FAIL", detail)
        if rid == "negative_control":
            ok = row.get("output_mode") == "DIAGNOSTIC_ONLY" and row.get("status") not in ACCEPTED
            rep.add("Six-image regression", "negative_control stays diagnostic-only", "PASS" if ok else "FAIL",
                    f"status={row.get('status')} output_mode={row.get('output_mode')}")
    baseline_path = Path(args.baseline_summary)
    if not baseline_path.is_file():
        rep.add("Comparison", "accepted baseline", "FAIL", f"not found: {baseline_path}")
        return
    try:
        payload = load(baseline_path)
        accepted_rows, baseline_format = extract_rows(payload)
    except Exception as error:
        rep.add("Comparison", "accepted baseline format", "FAIL", f"{type(error).__name__}: {error}")
        return
    rep.add("Comparison", "accepted baseline format", "PASS", f"{baseline_format}, {len(accepted_rows)} row(s)")
    accepted_rows = [normalize_baseline_row(row) for row in accepted_rows]
    pairs, leftover_baseline, leftover_new = match_rows(accepted_rows, new_rows)
    for accepted in leftover_baseline:
        label = accepted.get("id") or accepted.get("source") or "?"
        rep.add("Comparison", f"{label}: present in new run", "FAIL", "accepted baseline row has no matching new row (compare id and source file name)")
    for current in leftover_new:
        label = current.get("id") or current.get("source") or "?"
        rep.add("Comparison", f"{label}: present in accepted baseline", "FAIL", "new row has no matching accepted row (compare id and source file name)")
    for accepted, current in pairs:
        rid = current.get("id") or accepted.get("id") or current.get("source") or "?"
        if accepted.get("source_sha256") is not None:
            same_source = accepted.get("source_sha256") == current.get("source_sha256")
            rep.add("Comparison", f"{rid}: source image matches accepted baseline", "PASS" if same_source else "FAIL",
                    "same image content" if same_source else f"accepted={str(accepted.get('source_sha256'))[:16]} new={str(current.get('source_sha256'))[:16]} - use the same images as the accepted run")
        diffs, extras = compare_row(accepted, current)
        detail = "; ".join(diffs[:8])
        if len(diffs) > 8:
            detail += f" (+{len(diffs) - 8} more)"
        rep.add("Comparison", f"{rid}: result matches accepted baseline", "PASS" if not diffs else "FAIL", detail)
        if extras:
            extra_detail = ", ".join(extras[:12])
            if len(extras) > 12:
                extra_detail += f" (+{len(extras) - 12} more)"
            rep.add("Comparison", f"{rid}: fields not in accepted baseline", "WARN", "new fields: " + extra_detail)
        accepted_hash, current_hash = accepted.get("image_sha256"), current.get("image_sha256")
        if accepted_hash is None or current_hash is None:
            rep.add("Comparison", f"{rid}: output image hash", "SKIP", "hash missing in baseline or new summary")
        else:
            rep.add("Comparison", f"{rid}: output image hash matches accepted baseline", "PASS" if accepted_hash == current_hash else "FAIL",
                    "identical" if accepted_hash == current_hash else f"accepted={str(accepted_hash)[:16]} new={str(current_hash)[:16]}")
        accepted_report, current_report = accepted.get("report_sha256"), current.get("report_sha256")
        if accepted_report is not None and current_report is not None and accepted_report != current_report:
            rep.add("Comparison", f"{rid}: report hash matches accepted baseline", "WARN",
                    "report hash differs; source path can change it - review the field comparison above")
        elif accepted_report is not None and current_report is not None:
            rep.add("Comparison", f"{rid}: report hash matches accepted baseline", "PASS", "identical")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--metric-report", required=True)
    parser.add_argument("--metric-image", required=True)
    parser.add_argument("--ground-truth", required=True)
    parser.add_argument("--real-summary", required=True)
    parser.add_argument("--baseline-summary", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rep = Report()
    check_thresholds(Path(args.root), rep)
    check_metric(args, rep)
    check_real(args, rep)
    Path(args.out).write_text(json.dumps({"checks": rep.checks, "passed": rep.passed()}, ensure_ascii=False, indent=2), encoding="utf-8")
    for check in rep.checks:
        suffix = " - " + check["detail"] if check["detail"] else ""
        print(f"[{check['result']}] {check['group']} / {check['name']}{suffix}", flush=True)
    return 0 if rep.passed() else 1


if __name__ == "__main__":
    raise SystemExit(main())
'@
Write-TextFile $helperPath $compareScript
$code = Invoke-PythonStep 'compare' @(
    $helperPath,
    '--root', $Root,
    '--metric-report', (Join-Path $metricOutput 'report.json'),
    '--metric-image', (Join-Path $metricOutput 'rectified.png'),
    '--ground-truth', $fixtureTruth,
    '--real-summary', (Join-Path $realOutput 'summary.json'),
    '--baseline-summary', $Baseline,
    '--out', $comparisonPath
)
if (Test-Path -LiteralPath $comparisonPath -PathType Leaf) {
    $comparison = Read-JsonFile $comparisonPath
    foreach ($check in @($comparison.checks)) {
        Add-Check $check.group $check.name $check.result $check.detail
    }
}
else {
    Add-Check 'Comparison' 'comparison helper' 'FAIL' "comparison.json was not produced (exit code $code; see compare logs)"
}

# ---------------------------------------------------------------- no source file changed during the run
$hashAfter = Get-SourceHashes
$changed = New-Object System.Collections.ArrayList
foreach ($key in $hashBefore.Keys) {
    if (-not $hashAfter.ContainsKey($key)) { [void]$changed.Add("removed: $key") }
    elseif ($hashAfter[$key] -ne $hashBefore[$key]) { [void]$changed.Add("changed: $key") }
}
foreach ($key in $hashAfter.Keys) {
    if (-not $hashBefore.ContainsKey($key)) { [void]$changed.Add("added: $key") }
}
if ($changed.Count -eq 0) {
    Add-Check 'Safety thresholds' 'no source file changed during the run' 'PASS' "$($hashBefore.Count) Python files unchanged"
}
else {
    Add-Check 'Safety thresholds' 'no source file changed during the run' 'FAIL' (($changed | Select-Object -First 10) -join ', ')
}

Write-Summary
$failed = @($script:Checks | Where-Object { $_.Result -eq 'FAIL' })
if ($failed.Count -gt 0) { exit 1 }
exit 0
