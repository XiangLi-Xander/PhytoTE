$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$parts = Get-ChildItem -Filter "best.pt.part-*" | Sort-Object Name
$out = [System.IO.File]::Create((Join-Path $PSScriptRoot "best.pt"))
try {
    foreach ($p in $parts) {
        $fs = [System.IO.File]::OpenRead($p.FullName)
        try { $fs.CopyTo($out) } finally { $fs.Close() }
    }
} finally { $out.Close() }
$expected = ((Get-Content (Join-Path $PSScriptRoot "best.pt.sha256") -Raw) -split "\s+")[0].ToUpper()
$actual = (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot "best.pt") -Algorithm SHA256).Hash
if ($actual -ne $expected) { throw "SHA256 mismatch: $actual != $expected" }
"best.pt reconstructed and verified ($actual)"
