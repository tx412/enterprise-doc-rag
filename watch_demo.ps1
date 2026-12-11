# ============================================================
# watch_demo.ps1 —— 公网演示看门狗（计划任务每 15 分钟一次，也可手动跑）
#   原则：只做「缺什么补什么」。隧道地址每次重建都会变，且 quick tunnel 有 IP 级 429 配额，
#         所以只有「本机服务真缺」或「cloudflared 进程真没了」才重建，且两次重建间隔 >= 30 分钟。
#   日志：watch.log（追加）  状态：_watch.json  互斥：_watch.lock（5 分钟内不重入）
# ============================================================
$ErrorActionPreference = 'Continue'
$root   = Split-Path -Parent $MyInvocation.MyCommand.Path
$log    = Join-Path $root 'watch.log'
$stateF = Join-Path $root '_watch.json'
$lockF  = Join-Path $root '_watch.lock'
$pub    = Join-Path $root 'publish_demo.ps1'
$demoJ  = Join-Path $root 'docs\demo.json'
$minGapTunnel = 1800

function Epoch { [long]([DateTimeOffset]::Now.ToUnixTimeSeconds()) }
function Line([string]$m) {
  $s = "[{0}] {1}" -f (Get-Date -Format 'MM-dd HH:mm:ss'), $m
  Add-Content -Path $log -Value $s -Encoding UTF8
  Write-Host $s
}
function PortUp([int]$Port) {
  $c = New-Object System.Net.Sockets.TcpClient
  try { $c.Connect('127.0.0.1', $Port); $true } catch { $false } finally { $c.Close() }
}
# 用独立进程跑 publish，避免继承 stdout 句柄导致调用方挂住
function Run-Pub([string[]]$Args2) {
  $o = Join-Path $root 'watch_pub.log'; $er = Join-Path $root 'watch_pub.err'
  Remove-Item $o, $er -ErrorAction SilentlyContinue
  $p = Start-Process -FilePath 'powershell.exe' `
        -ArgumentList (@('-NoProfile','-ExecutionPolicy','Bypass','-File', $pub) + $Args2) `
        -WorkingDirectory $root -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $o -RedirectStandardError $er
  if (-not $p.WaitForExit(600000)) { try { $p.Kill() } catch { }; Line 'publish 超时 600 秒，已终止' }
  Get-Content $o -Encoding UTF8 -ErrorAction SilentlyContinue | ForEach-Object { Line ("  pub| " + $_) }
}
function Read-DemoUrl {
  try { return [string]((Get-Content $demoJ -Raw -Encoding UTF8) | ConvertFrom-Json).url } catch { return '' }
}
function Save-State($o) { $o | ConvertTo-Json -Compress | Set-Content -Path $stateF -Encoding UTF8 }

if (Test-Path $lockF) {
  $age = ((Get-Date) - (Get-Item $lockF).LastWriteTime).TotalSeconds
  if ($age -lt 300) { Line ("上一轮仍在运行（{0} 秒前），本轮退出" -f [int]$age); exit 0 }
}
Set-Content -Path $lockF -Value (Get-Date -Format 's') -Encoding UTF8

Line '---- 看门狗开始 ----'
$st = @{ bad = 0; last_tunnel = 0; url = '' }
if (Test-Path $stateF) { try { $o = (Get-Content $stateF -Raw -Encoding UTF8) | ConvertFrom-Json; $st.bad = [int]$o.bad; $st.last_tunnel = [long]$o.last_tunnel; $st.url = [string]$o.url } catch { } }

$r = PortUp 6379
$b = PortUp 8010
$v = PortUp 4173
Line ("进程：redis=$r backend8010=$b preview4173=$v")

if (-not ($r -and $b -and $v)) {
  Line '本机服务缺失，重建（多半是重启导致，隧道一并重开）'
  Run-Pub @('-SkipBuild')
  $st.last_tunnel = Epoch; $st.bad = 0; $st.url = Read-DemoUrl
  Save-State $st; Remove-Item $lockF -ErrorAction SilentlyContinue
  Line '---- 看门狗结束（已重建）----'; exit 0
}

if (@(Get-Process cloudflared -ErrorAction SilentlyContinue).Count -eq 0) {
  $now = Epoch
  if (($now - [long]$st.last_tunnel) -lt $minGapTunnel) {
    Line ("cloudflared 不在，但距上次重建仅 {0} 分钟，未到 {1} 分钟下限，本轮跳过" -f [math]::Round(($now - [long]$st.last_tunnel)/60), [math]::Round($minGapTunnel/60))
  } else {
    Line 'cloudflared 进程消失，重开隧道'
    Run-Pub @('-OnlyTunnel','-SkipBuild')
    $st.last_tunnel = $now; $st.bad = 0; $st.url = Read-DemoUrl
    Save-State $st; Remove-Item $lockF -ErrorAction SilentlyContinue
    Line '---- 看门狗结束（隧道已重开）----'; exit 0
  }
}

if (-not $st.url) { $st.url = Read-DemoUrl }
if (-not $st.url) { Line 'demo.json 无 url，跳过公网探测'; Save-State $st; Remove-Item $lockF -ErrorAction SilentlyContinue; exit 0 }
try {
  $h = Invoke-RestMethod -Uri ($st.url + '/api/health') -TimeoutSec 20
  if ($h.status -eq 'ok' -and $h.demo -eq $true) {
    Line ("公网在线 chunks={0} 已用问答={1} redis={2}" -f $h.chunks, $h.demo_chats, $h.ocr_status.redis.state)
    $st.bad = 0
  } else { throw "status=$($h.status)" }
} catch {
  $st.bad = [int]$st.bad + 1
  Line ("公网探测失败（第 {0} 次）：{1}" -f $st.bad, $_.Exception.Message)
  if ($st.bad -ge 3) { Line '连续 3 次失败，重建隧道'; $st.bad = 0; Run-Pub @('-OnlyTunnel','-SkipBuild'); $st.last_tunnel = Epoch }
}
Save-State $st
Remove-Item $lockF -ErrorAction SilentlyContinue
Line '---- 看门狗结束 ----'
