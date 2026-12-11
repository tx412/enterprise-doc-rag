# ============================================================
# watch_demo.ps1 —— 公网演示看门狗（计划任务每 15 分钟一次，也可手动跑）
#   原则：只做「缺什么补什么」。隧道地址每次重建都会变，且 quick tunnel 有 IP 级 429 配额，
#         所以只有「本机服务真缺」或「cloudflared 进程真没了」才重建，且两次重建间隔 >= 30 分钟。
#   日志：watch.log（追加）  状态：_watch.json  互斥：_watch.lock（5 分钟内不重入）
# ============================================================
param(
  [switch]$SelfTest,
  [string]$Url = ''
)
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
  $txt = @(Get-Content $o -Encoding UTF8 -ErrorAction SilentlyContinue)
  # 兜底：若按 UTF-8 解出替换符，说明子进程还是 OEM 代码页输出，改用 ANSI 再读一次
  if (($txt -join "`n").Contains([char]0xFFFD)) { $txt = @(Get-Content $o -Encoding Default -ErrorAction SilentlyContinue) }
  foreach ($ln in $txt) { Line ("  pub| " + $ln) }
}
function Read-DemoUrl {
  try { return [string]((Get-Content $demoJ -Raw -Encoding UTF8) | ConvertFrom-Json).url } catch { return '' }
}
# ---- 公网探测三态：把「DNS 负缓存」和「服务真下线」分开 ----
#   ok    系统 DNS + HTTPS 正常
#   dns   系统 DNS 失败，但公共 DNS 能解析、curl --resolve 直连 200  -> 只是解析器在骗人，绝不能重建隧道
#   local 公网不通且本机 8010 也不健康 -> 问题在后端/整机，重建整套
#   down  公共 DNS 解析不出，或解析得出却连不上，而本机后端健康 -> 隧道真没了
function Probe-Local {
  try {
    $lh = Invoke-RestMethod -Uri 'http://127.0.0.1:8010/api/health' -TimeoutSec 10
    return ($lh.status -eq 'ok')
  } catch { return $false }
}
function Get-PublicIp([string]$Hst) {
  $all = @()
  foreach ($d in @('223.5.5.5', '119.29.29.29', '8.8.8.8')) {
    foreach ($ty in @('A', 'AAAA')) {
      try {
        $recs = Resolve-DnsName -Name $Hst -Server $d -Type $ty -ErrorAction Stop
        foreach ($x in $recs) { if ($x.IPAddress) { $all += [string]$x.IPAddress } }
      } catch { }
    }
    if ($all.Count -gt 0) { break }
  }
  return @($all | Select-Object -Unique)
}
function Test-Public([string]$U) {
  $Hst = ([Uri]$U).Host
  $res = @{ state = 'ok'; data = $null; via = ''; msg = '' }
  $sysFail = ''
  if ($env:RAG_WATCH_SKIP_SYS -eq '1') {
    $sysFail = '（自检：已按 RAG_WATCH_SKIP_SYS=1 跳过系统 DNS 探测）'
  } else {
    try {
      $r = Invoke-RestMethod -Uri ($U + '/api/health') -TimeoutSec 20
      if ($r.status -eq 'ok' -and $r.demo -eq $true) { $res.data = $r; $res.via = 'system-dns'; return $res }
      $res.state = 'down'; $res.via = 'http status=' + [string]$r.status; return $res
    } catch { $sysFail = $_.Exception.Message }
  }
  $ips = Get-PublicIp $Hst
  if ($ips.Count -eq 0) {
    if (-not (Probe-Local)) { $res.state = 'local'; $res.via = 'no-dns-record + 本机8010不通'; $res.msg = $sysFail; return $res }
    $res.state = 'down'; $res.via = '公共DNS也解析不出(no-dns-record)'; $res.msg = $sysFail; return $res
  }
  $tmp = Join-Path $root '_probe_health.json'
  foreach ($ip in $ips) {
    $rp = [string]$ip
    if ($ip -match ':') { $rp = '[' + $ip + ']' }
    $code = ''
    try { $code = & curl.exe -s -o $tmp -w '%{http_code}' --max-time 25 --resolve ($Hst + ':443:' + $rp) ($U + '/api/health') 2>$null } catch { }
    if ([string]$code -eq '200') {
      try { $res.data = (Get-Content $tmp -Raw -Encoding UTF8) | ConvertFrom-Json } catch { }
      $res.state = 'dns'; $res.via = $rp; $res.msg = $sysFail; return $res
    }
  }
  if (-not (Probe-Local)) { $res.state = 'local'; $res.via = '解析到 ' + ($ips -join ',') + ' 但公网不通，且本机8010不通'; $res.msg = $sysFail; return $res }
  $res.state = 'down'; $res.via = '解析到 ' + ($ips -join ',') + ' 但公网不通（本机后端健康）'; $res.msg = $sysFail
  return $res
}
function Save-State($o) { $o | ConvertTo-Json -Compress | Set-Content -Path $stateF -Encoding UTF8 }

if ($SelfTest) {
  $targets = @()
  if ($Url) { $targets += $Url } else { $u0 = Read-DemoUrl; if ($u0) { $targets += $u0 } }
  $targets += 'https://zz-nonexistent-9k7q.trycloudflare.com'
  foreach ($tg in $targets) {
    $t0 = Get-Date
    $pr = Test-Public $tg
    Write-Host ("SELFTEST {0}`n  -> state={1} via={2} chunks={3} 耗时={4}ms msg={5}" -f $tg, $pr.state, $pr.via, $pr.data.chunks, [int]((Get-Date) - $t0).TotalMilliseconds, $pr.msg)
  }
  exit 0
}

if (Test-Path $lockF) {
  $age = ((Get-Date) - (Get-Item $lockF).LastWriteTime).TotalSeconds
  if ($age -lt 300) { Line ("上一轮仍在运行（{0} 秒前），本轮退出" -f [int]$age); exit 0 }
}
Set-Content -Path $lockF -Value (Get-Date -Format 's') -Encoding UTF8

Line '---- 看门狗开始 ----'
$st = @{ bad = 0; bad_local = 0; last_tunnel = 0; url = ''; chats = -1; chats_day = '' }
if (Test-Path $stateF) { try { $o = (Get-Content $stateF -Raw -Encoding UTF8) | ConvertFrom-Json; $st.bad = [int]$o.bad; $st.bad_local = [int]$o.bad_local; $st.last_tunnel = [long]$o.last_tunnel; $st.url = [string]$o.url; $st.chats = [int]$o.chats; $st.chats_day = [string]$o.chats_day } catch { } }

$r = PortUp 6379
$b = PortUp 8010
$v = PortUp 4173
Line ("进程：redis=$r backend8010=$b preview4173=$v")

if (-not ($r -and $b -and $v)) {
  Line '本机服务缺失，重建（多半是重启导致，隧道一并重开）'
  Run-Pub @('-SkipBuild','-KeepTunnel')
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
$p = Test-Public $st.url
if ($p.state -eq 'ok') {
  Line ("公网在线 chunks={0} 已用问答={1} redis={2}（走 {3}）" -f $p.data.chunks, $p.data.demo_chats, $p.data.ocr_status.redis.state, $p.via)
  # 配额单调性不变量：同一自然日内 INCR 只能不减。
  # 12-11 曾出现 13 -> 9 的回退，当时只能猜；现在自己会报警。
  $nowChats = [int]$p.data.demo_chats
  $nowDay = [string]$p.data.demo_day
  if ($st.chats_day -eq $nowDay -and [int]$st.chats -ge 0 -and $nowChats -lt [int]$st.chats) {
    Line ("配额回退！{0} -> {1}（同日 {2}，INCR 应单调不降，查 Redis 键/TTL/实例）" -f [int]$st.chats, $nowChats, $nowDay)
  }
  $st.chats = $nowChats
  $st.chats_day = $nowDay
  $st.bad = 0; $st.bad_local = 0
} elseif ($p.state -eq 'dns') {
  Line ("服务其实是活的：系统侧解析失败（{0}），但公共 DNS 解析到 {1} 后 curl --resolve 拿到 200" -f $p.msg, $p.via)
  Line '  -> 判定为本地/运营商 DNS 负缓存：不重建隧道（重建只会换个新域名继续被负缓存）'
  $st.bad = 0; $st.bad_local = 0
} elseif ($p.state -eq 'local') {
  $st.bad_local = [int]$st.bad_local + 1
  Line ("本机后端 8010 也不健康（连续第 {0} 次）：{1} {2}" -f $st.bad_local, $p.via, $p.msg)
  if ($st.bad_local -ge 2) { Line '连续 2 次本机后端异常 -> 重建整套（含隧道）'; $st.bad_local = 0; $st.bad = 0; Run-Pub @('-SkipBuild','-KeepTunnel'); $st.last_tunnel = Epoch }
} else {
  $st.bad = [int]$st.bad + 1
  Line ("公网确认真下线（第 {0} 次）：{1}" -f $st.bad, $p.via)
  if ($st.bad -ge 2) { Line '连续 2 次确认真下线 -> 重建隧道'; $st.bad = 0; Run-Pub @('-OnlyTunnel','-SkipBuild'); $st.last_tunnel = Epoch }
}
Save-State $st
Remove-Item $lockF -ErrorAction SilentlyContinue
Line '---- 看门狗结束 ----'
