# smoke test for the marrow endpoints against a running llama-server
# usage: powershell -File smoke-test.ps1 [baseurl]   (default http://127.0.0.1:8478)
param([string]$BaseUrl = "http://127.0.0.1:8478")

$ErrorActionPreference = "Stop"
$fail = 0

function Post($path, $body) {
    try {
        $json = $body | ConvertTo-Json -Compress -Depth 5
        $bytes = [System.Text.Encoding]::UTF8.GetBytes($json)
        $r = Invoke-RestMethod -Uri "$BaseUrl$path" -Method POST -Body $bytes -ContentType "application/json; charset=utf-8" -TimeoutSec 300
        return @{ ok = $true; data = $r }
    } catch {
        $msg = $_.ErrorDetails.Message
        if (-not $msg) { $msg = $_.Exception.Message }
        return @{ ok = $false; err = $msg }
    }
}

function Check($name, $cond, $detail) {
    if ($cond) { Write-Host ("PASS  {0}  {1}" -f $name, $detail) }
    else { $script:fail++; Write-Host ("FAIL  {0}  {1}" -f $name, $detail) }
}

# --- tokenize (upstream, sanity) ---
$t = Post "/tokenize" @{ content = " the quick brown fox" }
Check "tokenize" $t.ok ($t.data.tokens -join ",")

# --- mint: fresh piece ---
$piece1 = [char]0x2205 + [string][char]0x2295 + [string][char]0x2295 + [string][char]0x2295 + [string][char]0x2295
$m1 = Post "/mint" @{ piece = $piece1; sources = @(279, 3974) }
Check "mint fresh" ($m1.ok -and $m1.data.id -ge $m1.data.n_vocab - 1) ("id={0} n_vocab={1}" -f $m1.data.id, $m1.data.n_vocab)
$id1 = $m1.data.id

# --- mint: idempotent for a living coat ---
$m2 = Post "/mint" @{ piece = $piece1; sources = @(279, 3974) }
Check "mint idempotent" ($m2.ok -and $m2.data.id -eq $id1) ("id={0}" -f $m2.data.id)

# --- mint: latin rejected ---
$ml = Post "/mint" @{ piece = "abcde"; sources = @() }
Check "mint latin rejected" (-not $ml.ok) ($ml.err)

# --- mint: out-of-range source rejected ---
$mb = Post "/mint" @{ piece = ([string][char]0x2299 * 5); sources = @(99999999) }
Check "mint bad source rejected" (-not $mb.ok) ($mb.err)

# --- echo: the old killer (x norms) ---
$e = Post "/echo" @{ a = 3974; b = 38835; topk = 4 }
Check "echo base pair" ($e.ok -and $e.data.echoes.Count -ge 1) ("echoes={0} best_align={1}" -f $e.data.echoes.Count, $e.data.best_align)

# --- echo: with a minted candidate ---
$e2 = Post "/echo" @{ a = 279; b = 3974; cands = @($id1); topk = 4 }
Check "echo with marrow cand" $e2.ok ("echoes={0}" -f $e2.data.echoes.Count)

# --- step: base tokens only -> nothing to train, honest zero ---
$s0 = Post "/step" @{ tokens = @(279, 3974, 13876); reward = 1.0; eta = 0.002 }
Check "step base-only" ($s0.ok -and $s0.data.updated -eq 0) ("updated={0}" -f $s0.data.updated)

# --- step: replay through a minted symbol -> trains its row ---
$st = Post "/step" @{ tokens = @(279, 3974, 13876, 38835, $id1); reward = 1.0; eta = 0.002 }
Check "step trains minted" ($st.ok -and $st.data.updated -ge 1) ("updated={0} positions={1} avg_surprise={2}" -f $st.data.updated, $st.data.positions, $st.data.avg_surprise)

# --- drift: living words report their walk ---
$d = Post "/drift" @{ }
Check "drift" $d.ok ("drifts={0}" -f $d.data.drifts.Count)

# --- retire: lies detector ---
$rBase = Post "/retire" @{ id = 279 }
Check "retire base rejected" (-not $rBase.ok) ($rBase.err)
$rOob = Post "/retire" @{ id = 999999 }
Check "retire out-of-range rejected" (-not $rOob.ok) ($rOob.err)
$r1 = Post "/retire" @{ id = $id1 }
Check "retire living" ($r1.ok -and $r1.data.retired -eq $true) ("retired={0}" -f $r1.data.retired)

# --- re-mint the retired piece: must be a rebirth, a NEW id ---
$m3 = Post "/mint" @{ piece = $piece1; sources = @(279, 3974) }
Check "re-mint rebirths" ($m3.ok -and $m3.data.id -ne $id1) ("old={0} new={1}" -f $id1, $m3.data.id)
$id3 = $m3.data.id

# --- wake + bake cycle ---
$tok = Post "/tokenize" @{ content = " ocean" }
$base = $tok.data.tokens[0]
$w = Post "/wake" @{ id = $base }
Check "wake" ($w.ok -and $w.data.base -eq $base) ("clone={0}" -f $w.data.id)
$st2 = Post "/step" @{ tokens = @($base, 279, $w.data.id); reward = 1.0; eta = 0.002 }
Check "step trains woken" ($st2.ok -and $st2.data.updated -ge 1) ("updated={0}" -f $st2.data.updated)
$b = Post "/bake" @{ id = $w.data.id }
Check "bake" ($b.ok -and $b.data.baked -eq $true) ("baked={0} retired={1}" -f $b.data.baked, $b.data.retired)

# --- retire the reborn piece too, leave a clean slate ---
Post "/retire" @{ id = $id3 } | Out-Null

# --- dream boost: set, read back, clear ---
$db = Post "/dream" @{ boost = 0.8 }
Check "dream set" ($db.ok -and [math]::Abs([double]$db.data.dreaming - 0.8) -lt 0.01) ("dreaming={0}" -f $db.data.dreaming)
$db0 = Post "/dream" @{ boost = 0 }
Check "dream cleared" ($db0.ok -and [double]$db0.data.dreaming -eq 0) ("dreaming={0}" -f $db0.data.dreaming)

# --- exact step: the raw hidden state as the dream's direction ---
$mp = Post "/mint" @{ piece = ([string][char]0x2295 * 5); sources = @(279, 3974) }
$se = Post "/step" @{ tokens = @(279, 3974, 13876, 38835, $mp.data.id); reward = 1.0; eta = 0.05; exact = $true }
Check "step exact" ($se.ok -and $se.data.updated -ge 1) ("updated={0} r_eff={1}" -f $se.data.updated, $se.data.r_effective)
Post "/retire" @{ id = $mp.data.id } | Out-Null

# --- stars: the tongue as nodes and edges ---
$ms1 = Post "/mint" @{ piece = ([string][char]0x2261 + [string][char]0x2295 * 4); sources = @(279, 3974) }
$ms2 = Post "/mint" @{ piece = ([string][char]0x2262 + [string][char]0x2295 * 4); sources = @(279, 3974, $ms1.data.id) }
$st1 = Post "/stars" @{ min_sim = 0.05; k = 8 }
$st2 = Post "/stars" @{ ids = @($ms1.data.id, $ms2.data.id); min_sim = 0.05; k = 8 }
Check "stars all" ($st1.ok -and $st1.data.stars.Count -ge 2) ("stars={0} lines={1}" -f $st1.data.stars.Count, $st1.data.lines.Count)
Check "stars filtered" ($st2.ok -and $st2.data.stars.Count -eq 2) ("stars={0}" -f $st2.data.stars.Count)
Post "/retire" @{ id = $ms2.data.id } | Out-Null
Post "/retire" @{ id = $ms1.data.id } | Out-Null

# --- save: the ledger is written ---
$sv = Post "/save" @{ }
Check "save" ($sv.ok -and (Test-Path ([string]$sv.data.saved))) ("saved {0} words to {1}" -f $sv.data.words, $sv.data.saved)

# --- lifecycle: inherit, dissolve ---
$mi1 = Post "/mint" @{ piece = ([string][char]0x2230 + [string][char]0x2295 * 4); sources = @(279, 3974) }
Post "/retire" @{ id = $mi1.data.id } | Out-Null
$mi2 = Post "/mint" @{ piece = ([string][char]0x2230 + [string][char]0x2295 * 4); sources = @(); inherit = $true }
Check "rebirth inherits" ($mi2.ok -and $mi2.data.id -ne $mi1.data.id) ("id={0}" -f $mi2.data.id)
$dr2 = Post "/drift" @{ ids = @($mi2.data.id) }
Check "inherited drift born flat" ($dr2.ok -and $dr2.data.drifts.Count -ge 1) ("drifts={0}" -f $dr2.data.drifts.Count)
$dm = Post "/dissolve" @{ id = $mi2.data.id }
Check "dissolve" ($dm.ok -and $dm.data.emptied -eq $mi2.data.id) ("emptied={0}" -f $dm.data.emptied)
Post "/retire" @{ id = $mi2.data.id } | Out-Null

# --- plant: an explicit row from elsewhere ---
$pl = Post "/plant" @{ piece = ([string][char]0x2231 + [string][char]0x2295 * 4); row = (1..2048 | ForEach-Object { 0.001 }); sources = @(279, 3974) }
Check "plant" ($pl.ok -and $pl.data.planted -ge 1) ("planted={0}" -f $pl.data.planted)
$stx = Post "/stars" @{ ids = @($pl.data.planted); min_sim = -1; k = 4 }
$stxOk = $stx.ok -and ($stx.data.PSObject.Properties.name -contains "crowding")
Check "stars census" $stxOk ("crowding={0} capacity={1} retired={2}" -f $stx.data.crowding, $stx.data.capacity, $stx.data.retired)
Post "/retire" @{ id = $pl.data.planted } | Out-Null

Write-Host ""
if ($fail -eq 0) { Write-Host "all marrow endpoints green" -ForegroundColor Green }
else { Write-Host "$fail failures" -ForegroundColor Red; exit 1 }
