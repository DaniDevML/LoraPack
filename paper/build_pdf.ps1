# Renders paper.html to paper.pdf using headless Microsoft Edge (or Chrome).
# Usage (PowerShell):  .\paper\build_pdf.ps1
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$html = Join-Path $here 'paper.html'
$pdf  = Join-Path $here 'paper.pdf'
$candidates = @(
  'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',
  'C:\Program Files\Microsoft\Edge\Application\msedge.exe',
  'C:\Program Files\Google\Chrome\Application\chrome.exe',
  'C:\Program Files (x86)\Google\Chrome\Application\chrome.exe'
)
$browser = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $browser) { throw 'Edge or Chrome not found' }
if (Test-Path $pdf) { Remove-Item $pdf }
$uri = ([System.Uri]$html).AbsoluteUri
Start-Process -FilePath $browser -Wait -WindowStyle Hidden -ArgumentList @(
  '--headless=new', '--disable-gpu', '--no-pdf-header-footer', '--virtual-time-budget=8000',
  "--print-to-pdf=$pdf", $uri)
if (-not (Test-Path $pdf)) { throw 'PDF was not produced' }
Write-Host "Wrote $pdf ($((Get-Item $pdf).Length) bytes)"
