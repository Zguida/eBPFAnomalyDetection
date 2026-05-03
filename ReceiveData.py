from bcc import BPF
import ctypes
import os
import queue
import sys
import threading
import time
from collections import defaultdict

import numpy as np
import torch

from VAE import VAE, fixed_preprocess, reconstruction_losses, FEATURE_COLS

event_queue = queue.Queue(maxsize=10000)
pid_state = defaultdict(lambda: {'streak': 0, 'last_alert': 0.0})

DEBUG_EVENTS = os.getenv('CUSP_DEBUG', '0') == '1'
ALERT_COOLDOWN_SECONDS = 15
CONFIRMATION_WINDOWS = 2
STRONG_FEATURE_MIN = 20


class CuspEvent(ctypes.Structure):
    _fields_ = [
        ('pid', ctypes.c_uint32),
        ('reconstruction_error', ctypes.c_uint32),
        ('tracked_count', ctypes.c_uint32),
        ('read_count', ctypes.c_uint32),
        ('write_count', ctypes.c_uint32),
        ('open_count', ctypes.c_uint32),
        ('exec_count', ctypes.c_uint32),
        ('getdents_count', ctypes.c_uint32),
        ('socket_count', ctypes.c_uint32),
        ('connect_count', ctypes.c_uint32),
        ('mmap_count', ctypes.c_uint32),
        ('mprotect_count', ctypes.c_uint32),
        ('iat_mean_us', ctypes.c_uint64),
        ('iat_variance', ctypes.c_uint64),
        ('comm', ctypes.c_char * 16),
    ]


print('Loading VAE and feature caps...')
if not os.path.exists('feature_max.npy'):
    print('Error: feature_max.npy not found. Run AE.py first.')
    sys.exit(1)
feature_max = np.load('feature_max.npy').astype(np.float32)

vae_model = VAE(input_dim=len(FEATURE_COLS))
vae_model.load_state_dict(torch.load('vae_model.pth', map_location='cpu'))
vae_model.eval()

try:
    with open('vae_threshold.txt', 'r') as f:
        vae_threshold = float(f.read().strip())
    print(f'Loaded VAE threshold: {vae_threshold:.6f}')
except Exception:
    vae_threshold = 0.5
    print(f'Using fallback VAE threshold: {vae_threshold:.6f}')

try:
    with open('ae_threshold.txt', 'r') as f:
        ae_threshold = float(f.read().strip())
    print(f'Loaded AE threshold: {ae_threshold:.6f}')
except Exception:
    ae_threshold = 0.005
    print(f'Using fallback AE threshold: {ae_threshold:.6f}')


def make_feature_row(event):
    w_r_ratio = event['write_count'] / (event['read_count'] + 1.0)
    return np.array([[
        event['read_count'],
        event['write_count'],
        event['open_count'],
        event['exec_count'],
        event['getdents_count'],
        event['socket_count'],
        event['connect_count'],
        event['mmap_count'],
        event['mprotect_count'],
        w_r_ratio,
        event['iat_mean_us'],
        event['iat_variance'],
    ]], dtype=np.float32)


def decode_comm(raw_comm):
    return bytes(raw_comm).split(b'\0', 1)[0].decode(errors='replace') or 'Unknown'


def get_process_name(pid, fallback):
    cmdline = get_cmdline(pid)
    if cmdline:
        if 'WormSimulator.py' in cmdline:
            return f"{fallback} [WormSimulator.py]"
        if fallback in ('python', 'python3', 'Unknown'):
            return cmdline[:120]
    if fallback and fallback != 'Unknown':
        return fallback
    try:
        with open(f"/proc/{pid}/comm", 'r') as f:
            return f.read().strip() or 'Unknown'
    except Exception:
        return 'Unknown'


def get_cmdline(pid):
    try:
        with open(f"/proc/{pid}/cmdline", 'rb') as f:
            raw = f.read().strip(b'\0')
        return raw.replace(b'\0', b' ').decode(errors='replace')
    except Exception:
        return ''


def event_feature_summary(event):
    return (
        f"r:{event['read_count']} w:{event['write_count']} o:{event['open_count']} "
        f"x:{event['exec_count']} gd:{event['getdents_count']} "
        f"sock:{event['socket_count']} conn:{event['connect_count']} "
        f"mmap:{event['mmap_count']} mprot:{event['mprotect_count']} "
        f"iat:{event['iat_mean_us']}us var:{event['iat_variance']}"
    )


def has_strong_worm_signal(event):
    return (
        event['socket_count'] >= STRONG_FEATURE_MIN or
        event['connect_count'] >= STRONG_FEATURE_MIN or
        event['mprotect_count'] >= STRONG_FEATURE_MIN or
        event['exec_count'] > 0
    )


def should_alert(event, kernel_error, vae_loss, now):
    state = pid_state[event['pid']]
    
    vae_suspicious = vae_loss > vae_threshold
    ae_suspicious = kernel_error > ae_threshold
    
    suspicious = vae_suspicious or ae_suspicious
    if suspicious:
        state['streak'] += 1
    else:
        state['streak'] = 0
        return False, 'below threshold', 'None'

    strong_signal = has_strong_worm_signal(event)
    high_confidence = vae_loss >= (vae_threshold * 2.0) or kernel_error >= (ae_threshold * 2.0)
    confirmed = state['streak'] >= CONFIRMATION_WINDOWS

    if not (strong_signal or high_confidence or confirmed):
        return False, f"waiting for confirmation ({state['streak']}/{CONFIRMATION_WINDOWS})", 'None'

    if now - state['last_alert'] < ALERT_COOLDOWN_SECONDS:
        return False, 'cooldown', 'None'

    state['last_alert'] = now
    
    detecting_model = []
    if ae_suspicious:
        detecting_model.append("AE")
    if vae_suspicious:
        detecting_model.append("VAE")
        
    detection_source = " + ".join(detecting_model) if detecting_model else "Rules"

    if strong_signal:
        return True, 'strong syscall signal', detection_source
    if high_confidence:
        return True, 'high reconstruction loss', detection_source
    return True, 'repeated suspicious windows', detection_source


def inference_worker():
    while True:
        event = event_queue.get()
        if event is None:
            event_queue.task_done()
            break

        try:
            kernel_error = event['reconstruction_error'] / 1024.0
            raw_features = make_feature_row(event)
            scaled_features = fixed_preprocess(raw_features, feature_max)
            tensor_data = torch.FloatTensor(scaled_features)

            with torch.no_grad():
                vae_loss = reconstruction_losses(vae_model, tensor_data).item()

            now = time.time()
            alert, reason, source = should_alert(event, kernel_error, vae_loss, now)

            if DEBUG_EVENTS and not alert:
                print(
                    f"[{time.strftime('%H:%M:%S')}] AE-gated PID={event['pid']} "
                    f"({event['comm']}) AE={kernel_error:.6f}/{ae_threshold:.6f} "
                    f"VAE={vae_loss:.6f}/{vae_threshold:.6f} {reason}; "
                    f"{event_feature_summary(event)}"
                )

            if alert:
                process_name = get_process_name(event['pid'], event['comm'])
                print(f"[{time.strftime('%H:%M:%S')}] 🚨 CUSP EVENT DETECTED")
                print(f"  Detection Source: {source}")
                print(f"  PID: {event['pid']} ({process_name})")
                print(f"  Kernel AE verdict: {kernel_error:.6f} (Threshold: {ae_threshold:.6f})")
                print(f"  VAE verdict: {vae_loss:.6f} (Threshold: {vae_threshold:.6f})")
                print(f"  Reason: {reason}")
                print(f"  Features: {event_feature_summary(event)}")
                print('-' * 50)

        except Exception as e:
            print(f'[-] Error during VAE inference: {e}')
        finally:
            event_queue.task_done()


def process_event(cpu, data, size):
    event = ctypes.cast(data, ctypes.POINTER(CuspEvent)).contents
    event_dict = {
        'pid': event.pid,
        'reconstruction_error': event.reconstruction_error,
        'tracked_count': event.tracked_count,
        'read_count': event.read_count,
        'write_count': event.write_count,
        'open_count': event.open_count,
        'exec_count': event.exec_count,
        'getdents_count': event.getdents_count,
        'socket_count': event.socket_count,
        'connect_count': event.connect_count,
        'mmap_count': event.mmap_count,
        'mprotect_count': event.mprotect_count,
        'iat_mean_us': event.iat_mean_us,
        'iat_variance': event.iat_variance,
        'comm': decode_comm(event.comm),
    }

    try:
        event_queue.put_nowait(event_dict)
    except queue.Full:
        print('WARNING: event queue full; dropping suspicious AE sample')


if __name__ == '__main__':
    print('Initializing CUSP kernel-AE → userspace-VAE pipeline...')

    c_source_file = 'PackageData.c'
    if not os.path.isfile(c_source_file):
        print(f'Error: {c_source_file} not found.')
        sys.exit(1)

    if not os.path.isfile('ae_weights.h'):
        print('Error: ae_weights.h not found. Run AE.py first.')
        sys.exit(1)

    with open(c_source_file, 'r') as f:
        bpf_text = f.read()

    try:
        print('Compiling and loading in-kernel AE...')
        b = BPF(text=bpf_text, cflags=['-I.', '-Wno-pragma-unroll'])

        print("Opening perf buffer 'cusp_events'...")
        b['cusp_events'].open_perf_buffer(process_event, page_cnt=128)

        worker_thread = threading.Thread(target=inference_worker, daemon=True)
        worker_thread.start()

        print('Listening for AE-gated cusp events. Press Ctrl+C to exit.')
        while True:
            try:
                b.perf_buffer_poll(timeout=100)
            except KeyboardInterrupt:
                print('\nExiting Receiver.')
                event_queue.put(None)
                sys.exit(0)
    except Exception as e:
        print(f'\n[Error] Failed to run BPF program: {e}')
        sys.exit(1)
