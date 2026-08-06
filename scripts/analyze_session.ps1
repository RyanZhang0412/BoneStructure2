$csv = Get-ChildItem "F:\BoneStructure2\logs\session_*.csv" |
  Sort-Object LastWriteTime -Descending | Select-Object -First 1
Write-Host "File:" $csv.FullName

$byBone = @{}
Get-Content $csv.FullName | Select-Object -Skip 1 | ForEach-Object {
  $p = $_ -split ","
  if ($p.Length -lt 8) { return }
  $bone = $p[3]
  $len = $p[4]; $sig = $p[5]; $n = [int]$p[6]; $ok = $p[7]
  if ($ok -ne "1" -or $len -eq "") { return }
  if (-not $byBone.ContainsKey($bone)) {
    $byBone[$bone] = New-Object System.Collections.Generic.List[object]
  }
  $sigVal = $null
  if ($sig -ne "") { $sigVal = [double]$sig }
  $byBone[$bone].Add([pscustomobject]@{
    Len = [double]$len
    Sig = $sigVal
    N = $n
  })
}

function Get-Stats([double[]]$arr) {
  if ($null -eq $arr -or $arr.Count -eq 0) { return $null }
  $sorted = $arr | Sort-Object
  $med = $sorted[[int]($sorted.Count / 2)]
  $mean = ($arr | Measure-Object -Average).Average
  $min = $sorted[0]
  $max = $sorted[$sorted.Count - 1]
  $var = 0.0
  foreach ($v in $arr) { $var += ($v - $mean) * ($v - $mean) }
  $std = [math]::Sqrt($var / $arr.Count)
  return [pscustomobject]@{
    n = $arr.Count
    med = [math]::Round($med, 2)
    mean = [math]::Round($mean, 2)
    std = [math]::Round($std, 2)
    min = [math]::Round($min, 2)
    max = [math]::Round($max, 2)
    range = [math]::Round($max - $min, 2)
  }
}

Write-Host ""
$header = "{0,-16} {1,6} {2,8} {3,8} {4,8} {5,8} {6,8} {7,8}  {8}" -f `
  "bone", "frames", "med_cm", "mean_cm", "std_cm", "min", "max", "range", "verdict"
Write-Host $header
Write-Host ("-" * 100)

$byBone.GetEnumerator() | Sort-Object Name | ForEach-Object {
  $name = $_.Key
  $rows = $_.Value
  $stable = @($rows | Where-Object { $_.N -ge 5 } | ForEach-Object { $_.Len })
  $use = if ($stable.Count -ge 10) { $stable } else { @($rows | ForEach-Object { $_.Len }) }
  $tag = if ($stable.Count -ge 10) { "stable" } else { "all" }
  $s = Get-Stats $use
  if (-not $s) { return }
  $verdict = if ($s.std -lt 0.5) { "good" }
    elseif ($s.std -lt 1.0) { "ok" }
    elseif ($s.std -lt 2.0) { "high" }
    else { "very-high" }
  $sigs = @($rows | Where-Object { $_.N -ge 5 -and $null -ne $_.Sig } | ForEach-Object { $_.Sig })
  $sigMed = "-"
  if ($sigs.Count -gt 0) {
    $ss = $sigs | Sort-Object
    $sigMed = [math]::Round($ss[[int]($ss.Count / 2)], 2)
  }
  $line = "{0,-16} {1,6} {2,8} {3,8} {4,8} {5,8} {6,8} {7,8}  {8,-10} win_sigma={9} ({10})" -f `
    $name, $s.n, $s.med, $s.mean, $s.std, $s.min, $s.max, $s.range, $verdict, $sigMed, $tag
  Write-Host $line
}

Write-Host ""
Write-Host "std_cm = stddev of bone length over session (cm). Thresholds: good lt 0.5 | ok lt 1 | high lt 2 | else very-high"
Write-Host "Left-Right median gap:"
foreach ($base in @("upper_arm", "forearm", "thigh", "shin")) {
  $Lk = "${base}_L"; $Rk = "${base}_R"
  if ($byBone.ContainsKey($Lk) -and $byBone.ContainsKey($Rk)) {
    $lArr = @($byBone[$Lk] | ForEach-Object { $_.Len } | Sort-Object)
    $rArr = @($byBone[$Rk] | ForEach-Object { $_.Len } | Sort-Object)
    $lMed = $lArr[[int]($lArr.Count / 2)]
    $rMed = $rArr[[int]($rArr.Count / 2)]
    $d = [math]::Abs($lMed - $rMed)
    Write-Host ("  {0,-12} L={1:n2}  R={2:n2}  absdiff={3:n2} cm" -f $base, $lMed, $rMed, $d)
  }
}
