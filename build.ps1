param(
    [switch]$Clean,
    [switch]$NoRun
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$BuildDir = Join-Path $Root "build"
$BinDir = Join-Path $Root "bin"

if ($Clean) {
    if (Test-Path $BuildDir) { Remove-Item -Recurse -Force $BuildDir }
    if (Test-Path $BinDir) { Remove-Item -Recurse -Force $BinDir }
}

New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null

$Gxx = "g++"
$Inc = "-I$Root/include"
$Common = @("-std=c++17", "-O3", "-Wall", "-Wextra", "-Wno-unused-parameter", "-DNDEBUG", $Inc)
$ScalarFlags = $Common + @("-march=x86-64", "-mno-avx", "-mno-avx2", "-mno-fma", "-ffp-contract=off", "-fno-tree-vectorize", "-fno-tree-slp-vectorize")
$AutoVecFlags = $Common + @("-march=native")
$Avx2Flags = $Common + @("-mavx2", "-mfma", "-mbmi", "-mbmi2", "-mlzcnt", "-mpopcnt", "-mtune=native")

function Compile-Obj {
    param([string]$Src, [string]$Obj, [string[]]$Flags)
    $srcPath = Join-Path $Root $Src
    $objPath = Join-Path $BuildDir $Obj
    Write-Host "  [CXX] $Src"
    & $Gxx @Flags -c $srcPath -o $objPath
    if ($LASTEXITCODE -ne 0) { throw "Failed compiling $Src" }
    return $objPath
}

Write-Host "=== Building mkdb (Mini-kdb+ Columnar Engine) ==="
$t0 = Get-Date

$objs = @()
$objs += Compile-Obj "src/platform.cpp"        "platform.o"        $Common
$objs += Compile-Obj "src/thread_pool.cpp"     "thread_pool.o"     $Common
$objs += Compile-Obj "src/cpu_features.cpp"    "cpu_features.o"    $Common
$objs += Compile-Obj "src/codec_scalar.cpp"    "codec_scalar.o"    $ScalarFlags
$objs += Compile-Obj "src/codec_avx2.cpp"      "codec_avx2.o"      $Avx2Flags
$objs += Compile-Obj "src/column.cpp"          "column.o"          $Common
$objs += Compile-Obj "src/table.cpp"           "table.o"           $Common
$objs += Compile-Obj "src/wal.cpp"             "wal.o"             $Common
$objs += Compile-Obj "src/hdb.cpp"             "hdb.o"             $Common
$objs += Compile-Obj "src/lockfree_ingest.cpp" "lockfree_ingest.o" $Common
$objs += Compile-Obj "src/feed_bridge.cpp"     "feed_bridge.o"     $Common
$objs += Compile-Obj "src/server.cpp"          "server.o"          $Common
$objs += Compile-Obj "src/kernels_scalar.cpp"  "kernels_scalar.o"  $ScalarFlags
$objs += Compile-Obj "src/kernels_autovec.cpp" "kernels_autovec.o" $AutoVecFlags
$objs += Compile-Obj "src/kernels_avx2.cpp"    "kernels_avx2.o"    $Avx2Flags
$objs += Compile-Obj "src/kernels_avx512.cpp"  "kernels_avx512.o"  $Common
$objs += Compile-Obj "src/kernels_mt.cpp"      "kernels_mt.o"      $Common
$objs += Compile-Obj "src/generator.cpp"       "generator.o"       $Common
$objs += Compile-Obj "src/query_parser.cpp"    "query_parser.o"    $Common
$objs += Compile-Obj "src/query_exec.cpp"      "query_exec.o"      $Common
$cApiObj = Compile-Obj "src/c_api.cpp"         "c_api.o"           $Common

$mainObj  = Compile-Obj "src/main.cpp"        "main.o"       $Common
$benchObj = Compile-Obj "src/bench_main.cpp"  "bench_main.o" $Common
$testObj  = Compile-Obj "tests/test_main.cpp" "test_main.o"  $Common

$LinkFlags = @("-O3", "-pthread", "-static-libgcc", "-static-libstdc++", "-lws2_32")

Write-Host "  [LINK] bin/mkdb.exe"
& $Gxx @objs $mainObj @LinkFlags -o (Join-Path $BinDir "mkdb.exe")
if ($LASTEXITCODE -ne 0) { throw "Failed linking mkdb.exe" }

Write-Host "  [LINK] bin/mkdb_bench.exe"
& $Gxx @objs $benchObj @LinkFlags -o (Join-Path $BinDir "mkdb_bench.exe")
if ($LASTEXITCODE -ne 0) { throw "Failed linking mkdb_bench.exe" }

Write-Host "  [LINK] bin/mkdb_tests.exe"
& $Gxx @objs $testObj @LinkFlags -o (Join-Path $BinDir "mkdb_tests.exe")
if ($LASTEXITCODE -ne 0) { throw "Failed linking mkdb_tests.exe" }

Write-Host "  [LINK] bin/mkdb_c.dll"
$DllLinkFlags = @("-O3", "-static-libgcc", "-static-libstdc++", "-Wl,-Bstatic", "-lwinpthread", "-Wl,-Bdynamic", "-pthread", "-lws2_32")
& $Gxx -shared @objs $cApiObj @DllLinkFlags -o (Join-Path $BinDir "mkdb_c.dll")
if ($LASTEXITCODE -ne 0) { throw "Failed linking mkdb_c.dll" }

$elapsed = ((Get-Date) - $t0).TotalSeconds
Write-Host ("=== Build completed in {0:F2}s ===" -f $elapsed)
