$root = Join-Path $PSScriptRoot 'experiments\plus300'
foreach ($name in @('mobilenet', 'yolo')) {
    $log = Join-Path $root "$name\train.log"
    Write-Output "=== $name ==="
    if (Test-Path $log) {
        Get-Item $log | Select-Object LastWriteTime, Length
        Get-Content $log -Tail 5
    } else {
        Write-Output 'No log yet.'
    }
}
