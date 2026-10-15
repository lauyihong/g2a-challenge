# Checks from this PC that a Task3-2 model URL in submission\TASK32_MODELS_PRIVATE.txt is live:
# TLS + WebSocket upgrade on the secret path, the model's metadata greeting, and rejection of a wrong path.
# Handshake only (no inference). The URL is read from the private sheet and never printed.
# -Model is the route name in the URL: pi05, act, pi05-a15k, pi05-y30k, pi05-z30k-ema.
param([string]$Model = 'pi05')
$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$sheet = Join-Path $PSScriptRoot '..\submission\TASK32_MODELS_PRIVATE.txt'
$lines = [IO.File]::ReadAllLines($sheet)
$pattern = 'wss://\S+/policy/' + [regex]::Escape($Model) + '/\S+'
$index = -1
for ($i = 0; $i -lt $lines.Length; $i++) { if ($lines[$i] -match $pattern) { $index = $i; break } }
if ($index -lt 0) { Write-Host "[FAIL] no '$Model' URL found in $sheet"; exit 1 }
$url = [regex]::Match($lines[$index], $pattern).Value
# The model name is on the "Model name:" line just above the URL.
$name = $null
for ($j = $index - 1; $j -ge 0 -and $j -ge $index - 3; $j--) { if ($lines[$j] -match '^Model name:\s*(\S+)') { $name = $Matches[1]; break } }

function Get-Greeting([string]$target) {
    $ws = New-Object System.Net.WebSockets.ClientWebSocket
    $cts = New-Object System.Threading.CancellationTokenSource 20000
    try {
        # Assign to $null: PowerShell would otherwise emit the task's VoidTaskResult into the return value.
        $null = $ws.ConnectAsync([Uri]$target, $cts.Token).GetAwaiter().GetResult()
        $buffer = New-Object byte[] 65536
        $segment = New-Object System.ArraySegment[byte] -ArgumentList @(, $buffer)
        $stream = New-Object IO.MemoryStream
        do {
            $part = $ws.ReceiveAsync($segment, $cts.Token).GetAwaiter().GetResult()
            $stream.Write($buffer, 0, $part.Count)
        } until ($part.EndOfMessage)
        # The greeting is msgpack; its string fields are plain ASCII inside the bytes.
        return [Text.Encoding]::ASCII.GetString($stream.ToArray())
    } finally { $ws.Dispose() }
}

$ok = $true
$timer = [Diagnostics.Stopwatch]::StartNew()
try {
    $greeting = Get-Greeting $url
    Write-Host ("[PASS] connected and received greeting in {0} ms ({1} bytes)" -f $timer.ElapsedMilliseconds, $greeting.Length)
    $expected = @('tower-infer-v1')
    if ($name) { $expected += $name }
    foreach ($text in $expected) {
        if ($greeting.Contains($text)) { Write-Host "[PASS] greeting contains '$text'" }
        else { Write-Host "[FAIL] greeting does not contain '$text'"; $ok = $false }
    }
} catch {
    Write-Host "[FAIL] could not connect: $($_.Exception.GetBaseException().Message)"; $ok = $false
}
try {
    Get-Greeting ($url + '-invalid') | Out-Null
    Write-Host '[FAIL] a wrong path was accepted'; $ok = $false
} catch {
    Write-Host "[PASS] wrong path rejected: $($_.Exception.GetBaseException().Message)"
}
if ($ok) { Write-Host "RESULT: $Model URL is valid from this PC"; exit 0 }
Write-Host "RESULT: $Model URL check FAILED"; exit 1
