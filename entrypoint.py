# entrypoint.py

import os
import signal
import socket
import subprocess
import sys
import threading
import time


HOST = "0.0.0.0"
PORT = int(os.getenv("PORT", "8080"))

dashboard_process = None
evaluation_process = None


def _on_main_thread() -> bool:
    return threading.current_thread() is threading.main_thread()


def _running_under_streamlit() -> bool:
    """True when this script is being executed by Streamlit's ScriptRunner."""
    try:
        from streamlit.runtime import exists
        return exists()
    except Exception:
        return False


def wait_for_port(host, port, timeout=60):
    # 0.0.0.0 and :: are BIND addresses, not CONNECT addresses.
    # On Linux, connect(("0.0.0.0", ...)) is silently coerced to 127.0.0.1,
    # but on Windows it raises OSError / WSAEADDRNOTAVAIL (WinError 10049),
    # which is swallowed by the except clause and causes a false timeout.
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host

    print(f"⏳ Waiting for dashboard on {host}:{port}...")

    start_time = time.time()
    last_exc = None

    while time.time() - start_time < timeout:
        if dashboard_process is not None:
            return_code = dashboard_process.poll()
            if return_code is not None:
                print(
                    f"❌ Dashboard process stopped "
                    f"with exit code {return_code}"
                )
                return False

        try:
            with socket.create_connection((probe_host, port), timeout=1):
                print(f"✅ Dashboard is ready on http://localhost:{port}")
                return True
        except (ConnectionRefusedError, TimeoutError, OSError) as exc:
            last_exc = exc
            time.sleep(1)

    print(
        f"❌ Dashboard did not start within {timeout}s "
        f"(last error: {last_exc!r})"
    )
    return False


def shutdown(signum=None, frame=None):
    global dashboard_process
    global evaluation_process

    print("\n🛑 Shutting down RAG Evaluation System...")

    if evaluation_process is not None:
        if evaluation_process.poll() is None:
            evaluation_process.terminate()

    if dashboard_process is not None:
        if dashboard_process.poll() is None:
            dashboard_process.terminate()

    sys.exit(0)


def _register_signal_handlers():
    # Python only allows signal handlers to be installed from the main thread
    # of the main interpreter. Streamlit executes scripts in a worker thread,
    # so calling signal.signal() there raises:
    #     ValueError: signal only works in main thread of the main interpreter
    if not _on_main_thread():
        return

    signal.signal(signal.SIGINT, shutdown)

    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, shutdown)


_register_signal_handlers()


def main():
    global dashboard_process, evaluation_process

    print("=" * 60)
    print("🚀 RAG Evaluation System")
    print("=" * 60)

    # 1. Start dashboard first
    print("\n📊 Starting TruLens Dashboard...")
    dashboard_process = subprocess.Popen([sys.executable, "Dashboard.py"])

    # 2. Wait for dashboard
    if not wait_for_port(HOST, PORT, timeout=60):
        print("❌ Dashboard did not start.")
        shutdown()

    # 3. Start RAG evaluation
    print("\n🧪 Starting RAG evaluation...")
    evaluation_process = subprocess.Popen([sys.executable, "RAG_Eval.py"])
    evaluation_return_code = evaluation_process.wait()
    print(
        "\n🧪 RAG evaluation finished "
        f"with exit code {evaluation_return_code}"
    )

    # 4. Keep dashboard running
    print("\n" + "=" * 60)
    print("✅ Evaluation finished.")
    print("📊 TruLens Dashboard is still running.")
    print(f"🌐 Dashboard: http://localhost:{PORT}")
    print("=" * 60)

    try:
        dashboard_process.wait()
    except KeyboardInterrupt:
        shutdown()


if __name__ == "__main__" and not _running_under_streamlit():
    main()