import contextlib

import psutil


def kill_streamlit():
    port = 8501
    for proc in psutil.process_iter(["pid", "name"]):
        with contextlib.suppress(
            psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess
        ):
            connections = proc.connections()
            for conn in connections:
                if conn.laddr.port == port:
                    print(f"Killing process {proc.info['pid']} on port {port}...")
                    proc.terminate()


if __name__ == "__main__":
    kill_streamlit()
