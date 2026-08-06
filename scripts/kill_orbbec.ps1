$matches = Get-Process | Where-Object {
    $_.ProcessName -match 'ob_|orbbec|BoneStructure|OrbbecViewer'
}
if ($matches) {
    Write-Host "Found Orbbec-related processes:"
    $matches | Format-Table Id, ProcessName
    Write-Host "Killing them..."
    $matches | Stop-Process -Force
    Write-Host "Killed."
} else {
    Write-Host "No Orbbec processes running."
}
