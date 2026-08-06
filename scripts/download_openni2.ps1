$ErrorActionPreference = 'Stop'
$url = 'https://github.com/orbbec/OpenNI_SDK/releases/download/v2.3.0.86-beat6/OpenNI_2.3.0.86_202210111950_4c8f5aa4_beta6_windows_x64.zip'
$zip = 'F:\Orbbec\OpenNI2_win64.zip'
$dst = 'F:\Orbbec\OpenNI2'

New-Item -ItemType Directory -Force -Path 'F:\Orbbec' | Out-Null

$existing = Get-ChildItem $dst -Recurse -Filter 'OpenNI2.dll' -ErrorAction SilentlyContinue
if ($existing) {
    Write-Host "OpenNI2 already present:"
    $existing | Select-Object -First 5 -ExpandProperty FullName
    exit 0
}

Write-Host "Downloading OpenNI2 (~115MB)..."
Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing
Write-Host "Extracting..."
Expand-Archive -Path $zip -DestinationPath $dst -Force
Write-Host "Done. Looking for OpenNI2.dll..."
Get-ChildItem $dst -Recurse -Filter 'OpenNI2.dll' | Select-Object -First 10 -ExpandProperty FullName
