# 一键启动 RAG demo：后端 8000 + 前端 5173（已在跑的端口会自动跳过）
$root = Split-Path -Parent $MyInvocation.MyCommand.Path

function Test-Port([int]$Port) {
  $c = New-Object System.Net.Sockets.TcpClient
  try { $c.Connect('127.0.0.1', $Port); $true } catch { $false } finally { $c.Close() }
}

if (-not (Test-Port 8000)) {
  Write-Host '启动后端 uvicorn:8000 ...'
  Start-Process -FilePath (Join-Path $root '.venv\Scripts\python.exe') `
    -ArgumentList '-m','uvicorn','backend.main:app','--port','8000' `
    -WorkingDirectory $root -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $root 'server_out.log') `
    -RedirectStandardError (Join-Path $root 'server_err.log')
} else { Write-Host '后端已在运行，跳过' }

if (-not (Test-Port 5173)) {
  Write-Host '启动前端 vite:5173 ...'
  Start-Process -FilePath 'npm.cmd' -ArgumentList 'run','dev' `
    -WorkingDirectory (Join-Path $root 'frontend') -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $root 'front_out.log') `
    -RedirectStandardError (Join-Path $root 'front_err.log')
} else { Write-Host '前端已在运行，跳过' }

# 后端要加载 bge 模型 + reranker，通常 30~60 秒
$deadline = (Get-Date).AddSeconds(180)
$ready = $false
while ((Get-Date) -lt $deadline) {
  Start-Sleep -Seconds 5
  try {
    $h = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/api/health' -TimeoutSec 5
    if ($h.status -eq 'ok') { $ready = $true; break }
  } catch { }
  Write-Host '  等待后端加载模型...'
}

if ($ready) {
  Write-Host ''
  Write-Host '就绪：http://localhost:5173  （上传文档后侧栏会显示按格式自动选中的切块大小）'
  Start-Process 'http://localhost:5173'
} else {
  Write-Host '后端 180 秒内没起来，请看 server_err.log'
}