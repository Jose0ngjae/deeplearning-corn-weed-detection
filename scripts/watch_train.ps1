# Training log viewer: shows the tail of the current log (imgsz 960, then 1280), refreshed every 3 s.
# Closing the window does not stop training.
$logs = @("C:\Users\user\DeepLearning_project\logs\train_img960.log",
          "C:\Users\user\DeepLearning_project\logs\train_img1280.log")
$Host.UI.RawUI.WindowTitle = "YOLOv8s training log"
while ($true) {
    $cur = $logs | Where-Object { Test-Path $_ } | Select-Object -Last 1
    $lines = Get-Content $cur -Tail 25 -Encoding UTF8 | ForEach-Object { ($_ -split "`r")[-1] -replace "\x1b\[K", "" }
    Clear-Host
    Write-Host "== $(Split-Path $cur -Leaf)   $(Get-Date -Format 'HH:mm:ss')   (closing this window does not stop training)" -ForegroundColor Cyan
    $lines | ForEach-Object { Write-Host $_ }
    Start-Sleep 3
}
