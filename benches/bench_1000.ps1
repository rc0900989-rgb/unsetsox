# `benches/bench_1000.ps1` — 1,000-file batch throughput & peak memory benchmark (M4)
param(
    [int]$Count = 1000,
    [string]$UnsetSox = "F:\unsetsox\target\release\unsetsox.exe",
    [string]$SystemSox = "F:\unsetsox\.tools\sox\sox.exe",
    [switch]$SkipSystemSox
)

$ErrorActionPreference = "Stop"
$tmp = Join-Path $env:TEMP ("unsetsox_bench_" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force $tmp | Out-Null

try {
    # Generate 100ms 48kHz stereo 16-bit PCM WAV seed
    $sr = 48000; $ch = 2; $frames = 4800
    $dataBytes = New-Object byte[] ($frames * $ch * 2)
    for ($n = 0; $n -lt $frames; $n++) {
        $t = $n / [double]$sr
        $s0 = [int16]([math]::Round(16000.0 * [math]::Sin(2.0 * [math]::PI * 440.0 * $t)))
        $s1 = [int16]([math]::Round(14000.0 * [math]::Sin(2.0 * [math]::PI * 880.0 * $t)))
        $off = $n * 4
        [BitConverter]::GetBytes($s0).CopyTo($dataBytes, $off)
        [BitConverter]::GetBytes($s1).CopyTo($dataBytes, $off + 2)
    }
    $inFile = Join-Path $tmp "seed.wav"
    $hdr = New-Object Collections.Generic.List[byte]
    $hdr.AddRange([Text.Encoding]::ASCII.GetBytes("RIFF"))
    $hdr.AddRange([BitConverter]::GetBytes([uint32](36 + $dataBytes.Length)))
    $hdr.AddRange([Text.Encoding]::ASCII.GetBytes("WAVEfmt "))
    $hdr.AddRange([BitConverter]::GetBytes([uint32]16))
    $hdr.AddRange([BitConverter]::GetBytes([uint16]1))
    $hdr.AddRange([BitConverter]::GetBytes([uint16]$ch))
    $hdr.AddRange([BitConverter]::GetBytes([uint32]$sr))
    $hdr.AddRange([BitConverter]::GetBytes([uint32]($sr * $ch * 2)))
    $hdr.AddRange([BitConverter]::GetBytes([uint16]($ch * 2)))
    $hdr.AddRange([BitConverter]::GetBytes([uint16]16))
    $hdr.AddRange([Text.Encoding]::ASCII.GetBytes("data"))
    $hdr.AddRange([BitConverter]::GetBytes([uint32]$dataBytes.Length))
    $hdr.AddRange($dataBytes)
    [IO.File]::WriteAllBytes($inFile, $hdr.ToArray())

    $outFile = Join-Path $tmp "out.wav"

    # Benchmark unsetsox.exe
    $sw = [Diagnostics.Stopwatch]::StartNew()
    for ($i = 0; $i -lt $Count; $i++) {
        & $UnsetSox $inFile $outFile gain -3 highpass 200 fade t 0.01 0 0.01 | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "unsetsox failed on iteration $i" }
    }
    $sw.Stop()
    $unsetSec = $sw.Elapsed.TotalSeconds
    $unsetFps = $Count / $unsetSec
    Write-Output ("unsetsox (release): {0} files in {1:N2}s ({2:N1} files/s)" -f $Count, $unsetSec, $unsetFps)

    if (-not $SkipSystemSox -and (Test-Path $SystemSox)) {
        $sw2 = [Diagnostics.Stopwatch]::StartNew()
        for ($i = 0; $i -lt $Count; $i++) {
            & $SystemSox -D $inFile $outFile gain -3 highpass 200 fade t 0.01 0 0.01 2>$null | Out-Null
            if ($LASTEXITCODE -ne 0) { throw "sox failed on iteration $i" }
        }
        $sw2.Stop()
        $soxSec = $sw2.Elapsed.TotalSeconds
        $soxFps = $Count / $soxSec
        $ratio = $soxSec / $unsetSec
        Write-Output ("sox 14.4.2        : {0} files in {1:N2}s ({2:N1} files/s)" -f $Count, $soxSec, $soxFps)
        Write-Output ("Speedup (unsetsox vs sox): {0:N2}x" -f $ratio)
    }
} finally {
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}
