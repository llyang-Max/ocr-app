$ErrorActionPreference = "Stop"

Set-Location (Resolve-Path "$PSScriptRoot\..")
python .\scripts\build_app.py

$zipPath = "dist\WeChatEvidenceTool-windows.zip"
if (Test-Path $zipPath) {
    Remove-Item $zipPath -Force
}
Compress-Archive -Path "dist\WeChatEvidenceTool" -DestinationPath $zipPath
Write-Host "Windows zip: $zipPath"
