# 释放 8501 端口并启动选股器
$port = 8501
$procs = Get-NetTCPConnection -LocalPort $port -ErrorAction SilentlyContinue |
         Select-Object -ExpandProperty OwningProcess -Unique
if ($procs) {
    foreach ($p in $procs) {
        Write-Host "正在关闭占用端口 ${port} 的进程 (PID: $p)..."
        Stop-Process -Id $p -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Seconds 1
}
.\venv\Scripts\Activate.ps1
streamlit run app.py --server.port $port --server.headless true
