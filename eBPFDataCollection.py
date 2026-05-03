from bcc import BPF
import ctypes
import time
import pandas as pd
import os

ebpf_code = """
#include <uapi/linux/ptrace.h>
#include <linux/sched.h>

struct proc_metrics_t {
    u64 last_ts;
    u64 iat_sum_us;
    u64 iat_sq_sum;
    u32 tracked_count;
    u32 read_count;
    u32 write_count;
    u32 open_count;
    u32 exec_count;
    u32 getdents_count;
    u32 socket_count;
    u32 connect_count;
    u32 mmap_count;
    u32 mprotect_count;
};

struct cusp_event_t {
    u32 pid;
    u32 tracked_count;
    u32 read_count;
    u32 write_count;
    u32 open_count;
    u32 exec_count;
    u32 getdents_count;
    u32 socket_count;
    u32 connect_count;
    u32 mmap_count;
    u32 mprotect_count;
    u64 iat_mean_us;
    u64 iat_variance;
};

BPF_HASH(metrics, u32, struct proc_metrics_t);
BPF_PERF_OUTPUT(cusp_events);

TRACEPOINT_PROBE(raw_syscalls, sys_enter) {
    u32 pid = bpf_get_current_pid_tgid() >> 32;
    u32 sys_id = args->id;
    u64 ts = bpf_ktime_get_ns();

    bool is_tracked = false;
    if (sys_id == 0 || sys_id == 1 || sys_id == 257 || sys_id == 2 || sys_id == 59 || sys_id == 217 ||
        sys_id == 41 || sys_id == 42 || sys_id == 9 || sys_id == 10) {
        is_tracked = true;
    }

    if (!is_tracked) return 0;

    struct proc_metrics_t *stats = metrics.lookup(&pid);
    if (!stats) {
        struct proc_metrics_t zero = {};
        zero.last_ts = ts;
        metrics.update(&pid, &zero);
        stats = metrics.lookup(&pid);
        if (!stats) return 0;
    }

    if (stats->last_ts > 0) {
        u64 iat_ns = ts - stats->last_ts;
        u64 iat_us = iat_ns / 1000;
        stats->iat_sum_us += iat_us;
        stats->iat_sq_sum += (iat_us * iat_us); 
    }
    
    stats->last_ts = ts;
    stats->tracked_count++;

    if (sys_id == 0) stats->read_count++;
    else if (sys_id == 1) stats->write_count++;
    else if (sys_id == 257 || sys_id == 2) stats->open_count++;
    else if (sys_id == 59) stats->exec_count++;
    else if (sys_id == 217) stats->getdents_count++;
    else if (sys_id == 41) stats->socket_count++;
    else if (sys_id == 42) stats->connect_count++;
    else if (sys_id == 9) stats->mmap_count++;
    else if (sys_id == 10) stats->mprotect_count++;

    if (stats->tracked_count >= 250) {
        u64 count = stats->tracked_count;
        u64 iat_mean = stats->iat_sum_us / count;
        u64 iat_var = 0;
        u64 avg_sq = (stats->iat_sq_sum / count);
        if (avg_sq > (iat_mean * iat_mean)) {
            iat_var = avg_sq - (iat_mean * iat_mean);
        }

        struct cusp_event_t event = {};
        event.pid = pid;
        event.tracked_count = stats->tracked_count;
        event.read_count = stats->read_count;
        event.write_count = stats->write_count;
        event.open_count = stats->open_count;
        event.exec_count = stats->exec_count;
        event.getdents_count = stats->getdents_count;
        event.socket_count = stats->socket_count;
        event.connect_count = stats->connect_count;
        event.mmap_count = stats->mmap_count;
        event.mprotect_count = stats->mprotect_count;
        event.iat_mean_us = iat_mean;
        event.iat_variance = iat_var;

        cusp_events.perf_submit(args, &event, sizeof(event));

        stats->tracked_count = 0;
        stats->read_count = 0;
        stats->write_count = 0;
        stats->open_count = 0;
        stats->exec_count = 0;
        stats->getdents_count = 0;
        stats->socket_count = 0;
        stats->connect_count = 0;
        stats->mmap_count = 0;
        stats->mprotect_count = 0;
        stats->iat_sum_us = 0;
        stats->iat_sq_sum = 0;
    }

    return 0;
}
"""

class CuspEvent(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint32),
        ("tracked_count", ctypes.c_uint32),
        ("read_count", ctypes.c_uint32),
        ("write_count", ctypes.c_uint32),
        ("open_count", ctypes.c_uint32),
        ("exec_count", ctypes.c_uint32),
        ("getdents_count", ctypes.c_uint32),
        ("socket_count", ctypes.c_uint32),
        ("connect_count", ctypes.c_uint32),
        ("mmap_count", ctypes.c_uint32),
        ("mprotect_count", ctypes.c_uint32),
        ("iat_mean_us", ctypes.c_uint64),
        ("iat_variance", ctypes.c_uint64),
    ]

# 2. Initialize BPF
print("Compiling eBPF program...")
b = BPF(text=ebpf_code)

# 3. Setup PyTorch-Ready CSV Storage
CSV_FILE = "vae_training_features.csv"
columns = [
    'timestamp', 'pid', 'total_volume', 
    'read_freq', 'write_freq', 'open_freq', 'exec_freq', 'getdents_freq',
    'socket_freq', 'connect_freq', 'mmap_freq', 'mprotect_freq',
    'write_read_ratio', 'iat_mean_us', 'iat_variance', 'label'
]

if not os.path.isfile(CSV_FILE):
    pd.DataFrame(columns=columns).to_csv(CSV_FILE, index=False)

CURRENT_LABEL = 0
batch_data = []

def process_event(cpu, data, size):
    event = ctypes.cast(data, ctypes.POINTER(CuspEvent)).contents
    current_time = int(time.time())
    w_r_ratio = event.write_count / (event.read_count + 1)
    
    batch_data.append({
        'timestamp': current_time,
        'pid': event.pid,
        'total_volume': event.tracked_count,
        'read_freq': event.read_count,
        'write_freq': event.write_count,
        'open_freq': event.open_count,
        'exec_freq': event.exec_count,
        'getdents_freq': event.getdents_count,
        'socket_freq': event.socket_count,
        'connect_freq': event.connect_count,
        'mmap_freq': event.mmap_count,
        'mprotect_freq': event.mprotect_count,
        'write_read_ratio': round(w_r_ratio, 4),
        'iat_mean_us': round(float(event.iat_mean_us), 2),
        'iat_variance': round(float(event.iat_variance), 2),
        'label': CURRENT_LABEL
    })
    
    if len(batch_data) >= 1000:
        df = pd.DataFrame(batch_data)
        df.to_csv(CSV_FILE, mode='a', header=False, index=False)
        print(f"[{current_time}] Appended {len(batch_data)} windows.")
        batch_data.clear()

b["cusp_events"].open_perf_buffer(process_event)

import subprocess

print(f"Logging rich features to {CSV_FILE}. Press Ctrl+C to stop.")
print("Will collect benign data (label=0) for 5 minutes, then start the worm (label=1).")

start_time = time.time()
worm_started = False
worm_process = None

try:
    while True:
        b.perf_buffer_poll(timeout=100)
        
        elapsed = time.time() - start_time
        if not worm_started and elapsed > 300: # 5 minutes
            print("\n--- 5 minutes elapsed. Switching label to 1 and starting WormSimulator! ---")
            CURRENT_LABEL = 1
            worm_started = True
            worm_process = subprocess.Popen(["python3", "WormSimulator.py"])
            
        if worm_started and elapsed > 600: # Stop 5 mins after worm starts
            print("\n--- 10 minutes total elapsed. Stopping data collection. ---")
            break

except KeyboardInterrupt:
    print("\nData collection stopped by user.")
finally:
    if worm_process:
        print("Terminating worm simulator...")
        worm_process.terminate()
        worm_process.wait()
        os.system("rm -rf /tmp/sim_worm_dir_*")

    # Flush remaining data
    if batch_data:
        df = pd.DataFrame(batch_data)
        df.to_csv(CSV_FILE, mode='a', header=False, index=False)
        print(f"Flushed final {len(batch_data)} windows.")