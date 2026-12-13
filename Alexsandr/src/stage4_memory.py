"""Sample device-wide memory until the measured process exits."""

import subprocess
import sys
import time

import psutil


def main():
    owner = psutil.Process(int(sys.argv[1]))
    while owner.is_running():
        try:
            sample = subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    "0",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                timeout=2,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.SubprocessError):
            return
        sys.stdout.buffer.write(sample)
        sys.stdout.buffer.flush()
        time.sleep(0.25)


if __name__ == "__main__":
    main()
