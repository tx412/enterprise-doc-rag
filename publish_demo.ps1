# ============================================================
# publish_demo.ps1 —— 把只读 RAG 演示发布到公网（可重复执行，已在线的步骤自动跳过）
#   步骤：redis -> 构建只读前端 -> 演示后端8010 -> 预览4173 -> 公网隧道 -> 自检 -> docs/demo.json -> push
#   用法：  .\publish_demo.ps1              正常发布
#           .\publish_demo.ps1 -Check       只按现有地址做公网自检（不重开隧道、不提交）
#           .\publish_demo.ps1 -OnlyTunnel  跳过前端构建，只重探隧道
#           .\publish_demo.ps1 -NoPush      不提交 GitHub
#           .\publish_demo.ps1 -KeepTunnel 服务坏了但隧道仍活着时沿用现有地址，不换域名（省 429 配额，不让已传播的链接失效）
# ============================================================
param(
  [switch]$SkipBuild,
  [switch]$NoPush,
  [switch]$OnlyTunnel,
  [switch]$Check,
  [switch]$KeepTunnel,
  [int]$TunnelRetry = 5,
  [int]$TunnelWaitSec = 240
)
$ErrorActionPreference = 'Continue'
# 被 Start-Process 重定向时，控制台默认用 OEM 代码页(本机 936/GBK)输出，
# 上层按 UTF-8 读就会变成乱码并写进 watch.log —— 这里强制 UTF-8。
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }
$root     = Split-Path -Parent $MyInvocation.MyCommand.Path
$py       = Join-Path $root '.venv\Scripts\python.exe'
$redisExe = Join-Path $root 'tools_redis\redis5\redis-server.exe'
$redisCfg = Join-Path $root 'tools_redis\redis-cache.conf'
$cflared  = Join-Path $root 'tools_cf\cloudflared.exe'
$demoFile = Join-Path $root 'demo_docs\示例员工手册.md'
$demoJson = Join-Path $root 'docs\demo.json'

function Test-Port([int]$Port) {
  $c = New-Object System.Net.Sockets.TcpClient
  try { $c.Connect('127.0.0.1', $Port); $true } catch { $false } finally { $c.Close() }
}
function Log([string]$m) { Write-Host ("[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $m) }
function Write-Utf8NoBom([string]$Path, [string]$Text) {
  $enc = New-Object System.Text.UTF8Encoding($false)
  [System.IO.File]::WriteAllText($Path, $Text, $enc)
}
function Read-DemoUrl {
  if (-not (Test-Path $demoJson)) { return '' }
  $o = (Get-Content $demoJson -Raw -Encoding UTF8) | ConvertFrom-Json
  if ($o.url) { return $o.url } else { return '' }
}
# 新建隧道域名常被运营商 DNS 负缓存（实测约 1~2 天后自愈），故依次尝试系统 DNS 与公共 DNS
function Get-PublicIp([string]$H) {
  foreach ($dns in @($null, '223.5.5.5', '119.29.29.29', '8.8.8.8')) {
    try {
      if ($dns) { $r = Resolve-DnsName -Name $H -Server $dns -ErrorAction Stop }
      else      { $r = Resolve-DnsName -Name $H -ErrorAction Stop }
      $a = $r | Where-Object { $_.IPAddress } | Select-Object -First 1
      if ($a) { Log ("DNS {0} -> {1}" -f $(if($dns){$dns}else{'系统'}), $a.IPAddress); return $a.IPAddress }
    } catch { }
  }
  return ''
}
function Invoke-SelfCheck([string]$Url, [switch]$WithChat) {
  $h = ($Url -replace '^https://','')
  $ip = Get-PublicIp $h
  if (-not $ip) { Log '隧道域名暂无法解析（新建记录常被负缓存，等 1~2 分钟再跑 -Check）'; return }
  if ($ip -match ':') { $ip = "[$ip]" }
  $res = ("{0}:443:{1}" -f $h, $ip)
  Log ("首页：{0}" -f (curl.exe -s -o NUL -w "%{http_code} %{size_download}B %{time_total}s" --resolve $res --max-time 25 $Url))
  $api = curl.exe -s --resolve $res --max-time 25 ($Url + '/api/health')
  if (-not $api) { Log 'health 无响应'; return }
  $hj = $api | ConvertFrom-Json
  Log ("health：demo={0} chunks={1} preload={2} redis={3} 已用问答={4}" -f $hj.demo, $hj.chunks, $hj.demo_preload.status, $hj.ocr_status.redis.state, $hj.demo_chats)
  $probe = Join-Path $root '_probe.md'
  Set-Content -Path $probe -Value '# probe' -Encoding UTF8
  Log ("上传探测（应为 403）：{0}" -f (curl.exe -s --resolve $res --max-time 35 -o (Join-Path $root '_probe_resp.txt') -w "%{http_code}" -F ("file=@" + $probe) ($Url + '/api/upload')))
  Log ("课件探测（应 200 且无 MRR）：{0}" -f (curl.exe -s --resolve $res --max-time 25 -o (Join-Path $root '_lesson.txt') -w "%{http_code} %{size_download}B" ($Url + '/lesson-09.html')) + " 含MRR=" + ((Get-Content (Join-Path $root '_lesson.txt') -Raw -ErrorAction SilentlyContinue) -match 'MRR'))
  if ($WithChat) {
    & $py -c "import json,io;io.open(r'$root\_q.json','w',encoding='utf-8').write(json.dumps({'question':u'出差住宿每晚不能超过多少钱？'},ensure_ascii=False))"
    for ($i = 1; $i -le 2; $i++) {
      $w = curl.exe -s --resolve $res --max-time 90 -H 'Content-Type: application/json' --data-binary ("@" + (Join-Path $root '_q.json')) -o (Join-Path $root ("_chat{0}.json" -f $i)) -w "%{http_code} %{time_total}s" ($Url + '/api/chat')
      $cj = (Get-Content (Join-Path $root ("_chat{0}.json" -f $i)) -Raw -Encoding UTF8) | ConvertFrom-Json
      Log ("问答#{3} 客户端[{0}] 服务端total_ms={1} cached={2} tier={4} 原始耗时={5}" -f $w, $cj.timings.total_ms, $cj.cached, $i, $cj.cache, $cj.timings.orig_total_ms)
    }
  }
}

if ($Check) {
  $cu = Read-DemoUrl
  if (-not $cu) { Log 'docs/demo.json 里没有 url，演示当前登记为不在线'; exit 1 }
  Log ("只自检：{0}" -f $cu)
  Invoke-SelfCheck $cu -WithChat
  exit 0
}

# ---- 1. redis ----
if (-not (Test-Port 6379)) {
  if (Test-Path $redisExe) {
    Log '启动 redis-server:6379 ...'
    Start-Process -FilePath $redisExe -ArgumentList "`"$redisCfg`"" -WorkingDirectory $root -WindowStyle Hidden
    Start-Sleep -Seconds 3
  } else { Log '找不到 redis-server.exe，跳过（缓存退化为进程内 L1）' }
} else { Log 'redis 已在运行，跳过' }

# ---- 2. 只读前端构建（publicDir=false，课件不进包）----
$distDemo = Join-Path $root 'frontend\dist_demo'
if ($OnlyTunnel -and (Test-Path (Join-Path $distDemo 'index.html'))) {
  Log 'OnlyTunnel：沿用已构建的 dist_demo'
} elseif ($SkipBuild -and (Test-Path (Join-Path $distDemo 'index.html'))) {
  Log '跳过前端构建（-SkipBuild）'
} else {
  Log '构建只读演示前端 dist_demo ...'
  $env:RAG_DEMO_BUILD = '1'
  Push-Location (Join-Path $root 'frontend')
  npm run build:demo 2>&1 | Out-Null
  $env:RAG_DEMO_BUILD = $null
  Pop-Location
}
if (-not (Test-Path (Join-Path $distDemo 'index.html'))) { Log 'dist_demo 构建失败，退出'; exit 1 }
Log ("dist_demo 就绪，课件泄漏={0}" -f (Test-Path (Join-Path $distDemo 'lesson-04.html')))

# ---- 3. 演示后端 8010 ----
if (-not (Test-Port 8010)) {
  Log '启动演示后端 uvicorn:8010 ...'
  if (-not (Test-Path $demoFile)) { Log ("缺少预置语料 {0}，退出" -f $demoFile); exit 1 }
  $env:RAG_PUBLIC_DEMO  = 'on'
  $env:RAG_DEMO_FILE    = $demoFile
  $env:RAG_DEMO_CHAT_CAP= '300'
  $env:RAG_REDIS_URL    = 'redis://127.0.0.1:6379/1'
  Start-Process -FilePath $py -ArgumentList '-m','uvicorn','backend.main:app','--port','8010' `
    -WorkingDirectory $root -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $root 'demo_out.log') `
    -RedirectStandardError  (Join-Path $root 'demo_err.log')
  $env:RAG_PUBLIC_DEMO=$null; $env:RAG_DEMO_FILE=$null; $env:RAG_DEMO_CHAT_CAP=$null; $env:RAG_REDIS_URL=$null
} else { Log '演示后端已在运行，跳过' }

$deadline = (Get-Date).AddSeconds(240); $ready = $false
while ((Get-Date) -lt $deadline) {
  Start-Sleep -Seconds 5
  try {
    $h2 = Invoke-RestMethod -Uri 'http://127.0.0.1:8010/api/health' -TimeoutSec 6
    if ($h2.status -eq 'ok' -and $h2.demo -eq $true) {
      Log ("后端就绪 demo={0} chunks={1} preload={2}" -f $h2.demo, $h2.chunks, $h2.demo_preload.status)
      $ready = $true; break
    }
  } catch { }
  Log '  等待演示后端加载模型/预置语料...'
}
if (-not $ready) { Log '演示后端 240 秒未就绪，看 demo_err.log'; exit 1 }

# ---- 4. 预览 4173 ----
if (-not (Test-Port 4173)) {
  Log '启动预览服务 vite preview:4173 ...'
  $env:VITE_API_TARGET = 'http://127.0.0.1:8010'
  Start-Process -FilePath 'npm.cmd' -ArgumentList 'run','preview','--','--outDir','dist_demo','--port','4173','--host','127.0.0.1' `
    -WorkingDirectory (Join-Path $root 'frontend') -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $root 'preview_out.log') `
    -RedirectStandardError  (Join-Path $root 'preview_err.log')
  $env:VITE_API_TARGET = $null
  Start-Sleep -Seconds 6
} else { Log '预览服务已在运行，跳过' }

# ---- 5. 公网隧道（quick tunnel 有 IP 级 429 限流，退避重试；每次尝试都会消耗配额，勿高频）----
$url = ''
# -KeepTunnel：只要 demo.json 里的旧地址现在还能 200（8010/4173 已在第 3、4 步被拉起来），
# 就沿用旧地址。否则「后端崩一次」=「公网换一次域名」：别人手里的链接当场失效，
# 新域名还要再吃一轮 DNS 负缓存 + 一次 429 配额。
if ($KeepTunnel) {
  $old = ''
  if (Test-Path $demoJson) { try { $old = [string]((Get-Content $demoJson -Raw -Encoding UTF8) | ConvertFrom-Json).url } catch { $old = '' } }
  $nproc = @(Get-Process cloudflared -ErrorAction SilentlyContinue).Count
  if ($old -and $nproc -gt 0) {
    $oc = ''
    try { $oc = & curl.exe -s -o NUL -w '%{http_code}' --max-time 25 ($old + '/api/health') 2>$null } catch { $oc = '' }
    if ([string]$oc -eq '200') {
      Log ("-KeepTunnel：现有隧道探活 200（cloudflared {0} 个进程），沿用地址不换" -f $nproc)
      $url = $old
    } else {
      Log ("-KeepTunnel：旧地址探活返回 {0}，判定隧道已失效，走重建" -f [string]$oc)
    }
  } else {
    Log ("-KeepTunnel：但旧地址=[{0}] cloudflared 进程={1}，无隧道可复用，走重建" -f $old, $nproc)
  }
}
if (-not $url) {
for ($i = 1; $i -le $TunnelRetry; $i++) {
  Get-Process cloudflared -ErrorAction SilentlyContinue | Stop-Process -Force
  Start-Sleep -Seconds 2
  $eo = Join-Path $root 'pub_out.log'; $ee = Join-Path $root 'pub_err.log'
  Remove-Item $eo, $ee -ErrorAction SilentlyContinue
  Log ("启动 cloudflared（第 {0}/{1} 次）..." -f $i, $TunnelRetry)
  Start-Process -FilePath $cflared -ArgumentList 'tunnel','--url','http://127.0.0.1:4173','--no-autoupdate','--protocol','http2' `
    -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput $eo -RedirectStandardError $ee
  for ($s = 0; $s -lt 14; $s++) {
    Start-Sleep -Seconds 3
    if (-not (Test-Path $ee)) { continue }
    $t = Get-Content $ee -Raw -ErrorAction SilentlyContinue
    $m = [regex]::Match($t, 'https://[a-z0-9\-]+\.trycloudflare\.com')
    if ($m.Success) { $url = $m.Value; break }
    if ($t -match '429') { Log '  被限流 429，退避重试'; break }
  }
  if ($url) { break }
  Get-Process cloudflared -ErrorAction SilentlyContinue | Stop-Process -Force
  if ($i -lt $TunnelRetry) { Log ("  等待 {0} 秒后重试" -f $TunnelWaitSec); Start-Sleep -Seconds $TunnelWaitSec }
}
}   # end if (-not $url)：重建分支

if (-not $url) { Log '隧道未拿到 URL，docs/demo.json 写空串（页面显示"当前不在线"）' } else { Log ("隧道：{0}" -f $url) }

# ---- 6. 自检 ----
if ($url) { Invoke-SelfCheck $url -WithChat }

# ---- 7. 写 docs/demo.json ----
$note = '只读演示：不支持上传；问答按自然日限 300 问（Redis 计数，重启不清零，缓存命中不计额度）；隧道地址每次重启会变；演示期间电脑需开机且不合盖（已把 AC/DC 睡眠与休眠超时改 0，但本机电源方案不暴露合盖策略）；本文件由 publish_demo.ps1 自动维护'
$json = @"
{
  "url": "$url",
  "updated": "$(Get-Date -Format 'yyyy-MM-dd HH:mm')",
  "note": "$note"
}
"@
Write-Utf8NoBom $demoJson ($json + "`n")
Log '已写入 docs/demo.json'

# ---- 8. 提交推送 ----
if ($NoPush) { Log '-NoPush，跳过提交'; if ($url) { Write-Host $url }; exit 0 }
Push-Location $root
git add docs/demo.json 2>&1 | Out-Null
$dirty = (git status --porcelain docs/demo.json 2>&1 | Out-String).Trim()
if (-not $dirty) { Log 'docs/demo.json 无变化，跳过提交'; Pop-Location; if ($url) { Write-Host $url }; exit 0 }
$env:GCM_INTERACTIVE = 'never'; $env:GIT_TERMINAL_PROMPT = '0'
git commit -q -m "demo: 更新公网隧道地址 $(Get-Date -Format 'yyyy-MM-dd HH:mm')" 2>&1 | Out-Null
git push origin main 2>&1 | Out-Null
Pop-Location
Log '已推送（GitHub Pages 构建约 30~90 秒）'
if ($url) { Write-Host ''; Write-Host "公网演示： $url" }
Write-Host '入口页： https://tx412.github.io/enterprise-doc-rag/'
