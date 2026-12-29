import socket
import subprocess
from pathlib import Path


def main():
    with socket.socket() as connection:
        if connection.connect_ex(("127.0.0.1", 7233)) == 0:
            print("Local Temporal server already listening on port 7233.")
            return
    root = Path(r"D:\nextgo\Temporal-local")
    subprocess.run([str(root / "bin" / "temporal.exe"), "server", "start-dev", "--ip", "127.0.0.1", "--db-filename", str(root / "temporal.db")], check=True)


if __name__ == "__main__":
    main()
