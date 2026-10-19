$ErrorActionPreference = 'Stop'
$deliveryRoot = [IO.Path]::GetFullPath($PSScriptRoot)
$manifest = Get-Content -LiteralPath (Join-Path $deliveryRoot 'DELIVERY_MANIFEST.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$checked = 0
foreach ($entry in $manifest.PSObject.Properties) {
    $target = [IO.Path]::GetFullPath((Join-Path $deliveryRoot $entry.Name))
    if (-not $target.StartsWith($deliveryRoot + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Manifest path escaped delivery directory: $($entry.Name)"
    }
    $actual = (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $entry.Value) { throw "Checksum mismatch: $($entry.Name)" }
    $checked++
}
$result = [ordered]@{ verified_files = $checked; sha256 = 'all_match'; checked_utc = [DateTime]::UtcNow.ToString('o') }
$result | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $deliveryRoot 'MIRROR_VERIFICATION.json') -Encoding UTF8
$result | ConvertTo-Json
