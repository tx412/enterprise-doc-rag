# ============================================================
# publish_demo.ps1 —— 把只读 RAG 演示发布到公网（可重复执行，已在线的步骤自动跳过）
#   步骤：redis -> 构建只读前端 -> 演示后端8010 -> 预览4173 -> 公网隧道 -> 写 docs/demo.json -> push
#   用法：  .\publish_demo.ps1              正常发布
#          .\publish_demo.ps1 -SkipBuild    跳过 npm 构建（改过代码再去掉）
#          .\publish_demo.ps1 -NoPush       只探测隧道，不提交 GitHub
# ============================================================
param(
  [switch]$SkipBuild,
  [switch]$NoPush,
  [switch]$OnlyTunnel,
  [int]$TunnelRetry = 5,
  [int]$TunnelWaitSec = 240
)
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$py   = Join-Path $root '.venv\Scripts\python.exe'
$redisExe = Join-Path $root 'tools_redis\redis5\redis-server.exe'
$redisCfg = Join-Path $root 'tools_redis\redis-cache.conf'
$cflared  = Join-Path $root 'tools_cf\cloudflared.exe'
$demoFile = Join-Path $root 'demo_docs\示例员工手册.md'

function Test-Port([int]$Port) {
  $c = New-Object System.Net.Sockets.TcpClient
  try { $c.Connect('127.0.0.1', $Port); $true } catch { $false } finally { $c.Close() }
}
function Log([string]$m) { Write-Host ("[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $m) }
function Write-Utf8NoBom([string]$Path, [string]$Text) {
  $enc = New-Object System.Text.UTF8Encoding($false)
  [System.IO.File]::WriteAllText($Path, $Text, $enc)
}

# ---- 1. redis（缓存层，必须活着）----
if (-not (Test-Port 6379)) {
  if (Test-Path $redisExe) {
    Log '启动 redis-server:6379 ...'
    Start-Process -FilePath $redisExe -ArgumentList "`"$redisCfg`"" -WorkingDirectory $root -WindowStyle Hidden
    Start-Sleep -Seconds 3
  } else { Log '找不到 tools_redis\redis5\redis-server.exe，跳过（答案缓存会退化为内存 L1）' }
} else { Log 'redis 已在运行，跳过' }

# ---- 2. 只读前端构建（publicDir=false，课件不会进包）----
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
$lessonLeak = Test-Path (Join-Path $distDemo 'lesson-04.html')
Log ("dist_demo 就绪，课件泄漏={0}" -f $lessonLeak)

# ---- 3. 演示后端 8010（RAG_PUBLIC_DEMO=on / 独立 redis db1）----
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

# 等预置语料就绪（bge 模型加载 60~90 s）
$deadline = (Get-Date).AddSeconds(240); $ready = $false
while ((Get-Date) -lt $deadline) {
  Start-Sleep -Seconds 5
  try {
    $h = Invoke-RestMethod -Uri 'http://127.0.0.1:8010/api/health' -TimeoutSec 6
    if ($h.status -eq 'ok' -and $h.demo -eq $true) {
      Log ("后端就绪 demo={0} loaded={1} chunks={2} preload={3}" -f $h.demo, $h.loaded, $h.chunks, $h.demo_preload.status)
      $ready = $true; break
    }
  } catch { }
  Log '  等待演示后端加载模型/预置语料...'
}
if (-not $ready) { Log '演示后端 240 秒未就绪，看 demo_err.log'; exit 1 }

# ---- 4. 预览服务 4173（托管 dist_demo，反代到 8010）----
if (-not (Test-Port 4173)) {
  Log '启动预览服务 vite preview:4173 ...'
  $env:VITE_API_TARGET = 'http://127.0.0.1:8010'
  Push-Location (Join-Path $root 'frontend')
  Start-Process -FilePath 'npm.cmd' -ArgumentList 'run','preview','--','--outDir','dist_demo','--port','4173','--host','127.0.0.1' `
    -WorkingDirectory (Join-Path $root 'frontend') -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $root 'preview_out.log') `
    -RedirectStandardError  (Join-Path $root 'preview_err.log')
  $env:VITE_API_TARGET = $null
  Pop-Location
  Start-Sleep -Seconds 6
} else { Log '预览服务已在运行，跳过' }

# ---- 5. 公网隧道（quick tunnel 有 IP 级限流 429，退避重试）----
$url = ''
for ($i = 1; $i -le $TunnelRetry; $i++) {
  Get-Process cloudflared -ErrorAction SilentlyContinue | Stop-Process -Force
  Start-Sleep -Seconds 2
  $eo = Join-Path $root 'pub_out.log'; $ee = Join-Path $root 'pub_err.log'
  Remove-Item $eo, $ee -ErrorAction SilentlyContinue
  Log ("启动 cloudflared（第 {0}/{1} 次）..." -f $i, $TunnelRetry)
  Start-Process -FilePath $cflared -ArgumentList 'tunnel','--url','http://127.0.0.1:4173','--no-autoupdate','--protocol','http2' `
    -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput $eo -RedirectStandardError $ee
  for ($s = 0; $s -lt 12; $s++) {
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
if (-not $url) { Log '隧道未拿到 URL，docs/demo.json 将写空串（页面显示"当前不在线"）' }

# ---- 6. 自检（本机 ISP DNS 常对新建的 trycloudflare 域名返回负缓存，故用公共 DNS 解析 + curl --resolve）----
if ($url) {
  $host2 = ($url -replace '^https://','')
  $ip = ''
  foreach ($dns in '223.5.5.5','119.29.29.29','8.8.8.8') {
    try {
      $r = Resolve-DnsName -Name $host2 -Server $dns -ErrorAction Stop | Where-Object { $_.IPAddress } | Select-Object -First 1
      if ($r) { $ip = $r.IPAddress; Log ("DNS {0} -> {1}" -f $dns, $ip); break }
    } catch { }
  }
  if ($ip) {
    $res = curl.exe -s -o NUL -w "%{http_code} %{size_download} %{time_total}" --resolve ("{0}:443:{1}" -f $host2, $ip) --max-time 25 $url
    Log ("公网首页：{0}" -f $res)
    $api = curl.exe -s --resolve ("{0}:443:{1}" -f $host2, $ip) --max-time 25 ($url + '/api/health')
    if ($api) {
      $hj = $api | ConvertFrom-Json
      Log ("公网 health：demo={0} chunks={1} preload={2}" -f $hj.demo, $hj.chunks, $hj.demo_preload.status)
      $lk = curl.exe -s --resolve ("{0}:443:{1}" -f $host2, $ip) --max-time 25 -o NUL -w "%{http_code}" -X POST -F "x=1" ($url + '/api/upload')
      Log ("公网上传探测（应 403）：{0}" -f $lk)
    } else { Log '公网 health 无响应' }
  } else { Log '隧道域名在公共 DNS 上也未生效（可能要再等 1~2 分钟）' }
}

# ---- 7. 写 docs/demo.json ----
$note = '只读演示：不支持上传、每日限 300 问；隧道地址每次重启会变，本文件由 publish_demo.ps1 自动维护'
$json = @"
{
  "url": "$url",
  "updated": "$(Get-Date -Format 'yyyy-MM-dd HH:mm')",
  "note": "$note"
}
"@
Write-Utf8NoBom (Join-Path $root 'docs\demo.json') ($json + "`n")
Log "已写入 docs/demo.json"

# ---- 8. 提交推送 ----
if ($NoPush) { Log '-NoPush，跳过提交'; if ($url) { Write-Host $url }; exit 0 }
Push-Location $root
git add docs/demo.json 2>&1 | Out-Null
$dirty = (git status --porcelain docs/demo.json 2>&1 | Out-String).Trim()
if (-not $dirty) { Log 'docs/demo.json 无变化，跳过提交'; Pop-Location; if ($url) { Write-Host $url }; exit 0 }
git commit -m "demo: 更新公网隧道地址 $(Get-Date -Format 'yyyy-MM-dd HH:mm')" 2>&1 | Out-Null
$env:GCM_INTERACTIVE = 'never'; $env:GIT_TERMINAL_PROMPT = '0'
git push origin main 2>&1 | Out-Null
Pop-Location
Log '已推送（GitHub Pages 构建约 30~90 秒）'
if ($url) { Write-Host ''; Write-Host "公网演示： $url" }
Write-Host '入口页： https://tx412.github.io/enterprise-doc-rag/'
