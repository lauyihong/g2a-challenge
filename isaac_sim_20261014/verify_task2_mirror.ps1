$ErrorActionPreference = 'Stop'
$basePath = 'C:\Users\arche\Documents\tower-challenge\isaac_sim_20261014'
$manifestPath = Join-Path $basePath 'TASK2_DELIVERY_MANIFEST.json'
$manifest = Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
$count = 0
$totalBytes = [int64]0
foreach ($property in $manifest.PSObject.Properties) {
    $target = [IO.Path]::GetFullPath((Join-Path $basePath $property.Name))
    if (-not $target.StartsWith($basePath + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw "Manifest path outside allowed directory: $($property.Name)"
    }
    $item = Get-Item -LiteralPath $target
    if ($item.Length -ne $property.Value.bytes) { throw "Size mismatch: $($property.Name)" }
    $hash = (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($hash -ne $property.Value.sha256) { throw "Hash mismatch: $($property.Name)" }
    $count++
    $totalBytes += $item.Length
}
$result = [ordered]@{
    verified_utc = [DateTime]::UtcNow.ToString('o')
    files = $count
    bytes = $totalBytes
    all_sha256_match = $true
    manifest_sha256 = (Get-FileHash -LiteralPath $manifestPath -Algorithm SHA256).Hash.ToLowerInvariant()
    report_sha256 = (Get-FileHash -LiteralPath (Join-Path $basePath 'REPORT_codex_2.md') -Algorithm SHA256).Hash.ToLowerInvariant()
}
$json = $result | ConvertTo-Json
[IO.File]::WriteAllText((Join-Path $basePath 'MIRROR_VERIFICATION_TASK2.json'), $json, (New-Object Text.UTF8Encoding($false)))
Write-Output $json
