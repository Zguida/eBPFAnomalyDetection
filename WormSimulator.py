import os
import time
import random
import multiprocessing
import shutil
import socket
import mmap
import ctypes

libc = ctypes.CDLL(None, use_errno=True)
PROT_READ = 0x1
PROT_WRITE = 0x2
PROT_EXEC = 0x4
MAP_PRIVATE = 0x02
MAP_ANONYMOUS = 0x20
PAGE_SIZE = 4096

libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_long,
]
libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.prctl.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
PR_SET_NAME = 15


def set_process_name(name):
    libc.prctl(PR_SET_NAME, name[:15].encode(), 0, 0, 0)


def simulate_mprotect_burst(iterations):
    for _ in range(iterations):
        addr = libc.mmap(
            None,
            PAGE_SIZE,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0,
        )
        if addr == ctypes.c_void_p(-1).value:
            continue

        libc.mprotect(addr, PAGE_SIZE, PROT_READ | PROT_EXEC)
        libc.munmap(addr, PAGE_SIZE)

def simulate_worm_behavior(worker_id):
    set_process_name(f"fakeworm{worker_id}")
    print(f"[{os.getpid()}] Worker {worker_id}: Starting aggressive simulated worm behavior...")
    target_dir = f"/tmp/sim_worm_dir_{worker_id}"
    os.makedirs(target_dir, exist_ok=True)
    
    try:
        while True:
            # 1. Simulate aggressive directory scanning (getdents64)
            if random.random() > 0.3:
                for _ in range(random.randint(10, 80)):
                    try:
                        os.listdir('/tmp')
                        os.listdir('/etc')
                        os.listdir('/var/log')
                    except Exception:
                        pass
                
            # 2. Simulate rapid file creation/writing (write/open)
            if random.random() > 0.3:
                for i in range(random.randint(20, 150)):
                    try:
                        with open(f"{target_dir}/payload_{i}.bin", "w") as f:
                            f.write("MALICIOUS PAYLOAD " * random.randint(10, 100))
                    except Exception:
                        pass
                    
            # 3. Simulate rapid reading (read/open)
            if random.random() > 0.3:
                for i in range(random.randint(20, 150)):
                    try:
                        with open(f"{target_dir}/payload_{i}.bin", "r") as f:
                            data = f.read()
                    except Exception:
                        pass
                    
            # 4. Simulate execution (execve)
            if random.random() > 0.5:
                for _ in range(random.randint(2, 15)):
                    try:
                        os.system("ls /tmp > /dev/null 2>&1")
                    except Exception:
                        pass
            
            # 5. Simulate network probing locally so connect syscalls are quick and observable.
            if random.random() > 0.3:
                for _ in range(random.randint(20, 200)):
                    s = None
                    try:
                        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                        s.settimeout(0.001)
                        s.connect_ex(("127.0.0.1", random.randint(1, 65535)))
                    except Exception:
                        pass
                    finally:
                        if s is not None:
                            s.close()
                    
            # 6. Simulate Memory Evasion (mmap/mprotect)
            if random.random() > 0.3:
                simulate_mprotect_burst(random.randint(20, 120))

                for _ in range(random.randint(5, 30)):
                    try:
                        mem = mmap.mmap(-1, 4096, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, mmap.PROT_READ | mmap.PROT_WRITE)
                        mem.close()
                    except Exception:
                        pass

            time.sleep(random.uniform(0.01, 0.05))
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"Worker {worker_id} encountered an error: {e}")
    finally:
        print(f"[{os.getpid()}] Worker {worker_id}: Cleaning up {target_dir}...")
        shutil.rmtree(target_dir, ignore_errors=True)

if __name__ == "__main__":
    print("WARNING: This is a ROBUST and AGGRESSIVE simulator for training the eBPF Autoencoder.")
    print("It will generate rapid system calls to mimic a worm (getdents, open, read, write, execve, socket, connect, mmap, mprotect).")
    print("Press Ctrl+C to stop.")
    
    num_workers = 4
    processes = []
    
    try:
        worker_id_counter = 0
        while True:
            # Launch new processes up to the limit
            while len(processes) < num_workers:
                p = multiprocessing.Process(target=simulate_worm_behavior, args=(worker_id_counter,))
                p.start()
                processes.append((worker_id_counter, p))
                worker_id_counter += 1
                
            # Let them run for a short random time
            time.sleep(random.uniform(1.0, 5.0))
            
            # Randomly terminate one process to churn the PIDs
            if processes:
                idx = random.randint(0, len(processes) - 1)
                wid, p = processes.pop(idx)
                print(f"[Main] Terminating worker {wid} (PID: {p.pid}) to simulate process churn...")
                p.terminate()
                p.join()
                shutil.rmtree(f"/tmp/sim_worm_dir_{wid}", ignore_errors=True)
            
    except KeyboardInterrupt:
        print("\nSimulator stopped. Terminating workers...")
        for wid, p in processes:
            p.terminate()
            p.join()
            shutil.rmtree(f"/tmp/sim_worm_dir_{wid}", ignore_errors=True)
        print("Cleanup complete.")
