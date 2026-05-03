#include <uapi/linux/ptrace.h>
#include <linux/sched.h>
#include "ae_weights.h"

// 1. Metrics tracked per process
struct proc_metrics_t {
    u64 last_ts;         // Timestamp of the last syscall
    u64 iat_sum_us;      // Sum of Inter-Arrival Times (in microseconds)
    u64 iat_sq_sum;      // Sum of Squared IATs (for variance)
    u32 tracked_count;   // Total volume of TRACKED syscalls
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

// 2. Event structure matching Python's CuspEvent
struct cusp_event_t {
    u32 pid;
    u32 reconstruction_error; // Changed to u32 for eBPF fixed-point math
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
    char comm[TASK_COMM_LEN];
};

BPF_HASH(metrics, u32, struct proc_metrics_t);
BPF_PERF_OUTPUT(cusp_events);

#define NUM_FEATURES 12
#define LEAKY_RELU_DIVISOR 10ULL

// ---------------------------------------------------------
// IN-KERNEL AE FORWARD PASS (Actual Weights via Fixed-Point)
// ---------------------------------------------------------
static inline long long normalize_feature(u64 value, u64 cap) {
    if (cap == 0) return 0;
    if (value > cap) value = cap;
    return (long long)((value * SCALE_FACTOR + (cap / 2)) / cap);
}

static inline long long normalize_write_read_ratio(u32 write_count, u32 read_count) {
    u64 cap = feature_max[9];
    u64 denom = (u64)read_count + 1;
    u64 ratio_fp = ((u64)write_count * SCALE_FACTOR + (denom / 2)) / denom;
    u64 ratio_cap_fp = cap * SCALE_FACTOR;

    if (cap == 0) return 0;
    if (ratio_fp > ratio_cap_fp) ratio_fp = ratio_cap_fp;
    return (long long)((ratio_fp + (cap / 2)) / cap);
}

static inline long long leaky_relu_fixed(long long value) {
    if (value >= 0) return value;

    // eBPF does not allow signed division. Divide the magnitude as unsigned,
    // then restore the sign to approximate a 0.1 LeakyReLU slope.
    unsigned long long magnitude = (unsigned long long)(-value);
    return -(long long)(magnitude / LEAKY_RELU_DIVISOR);
}

static inline u32 compute_reconstruction_error(struct proc_metrics_t *stats, u64 *out_mean, u64 *out_var) {
    long long x[NUM_FEATURES];

    u64 count = stats->tracked_count > 0 ? stats->tracked_count : 1;
    u64 iat_mean = stats->iat_sum_us / count;
    // Prevent underflow during variance calc
    u64 iat_var = 0;
    u64 avg_sq = (stats->iat_sq_sum / count);
    if (avg_sq > (iat_mean * iat_mean)) {
        iat_var = avg_sq - (iat_mean * iat_mean);
    }

    *out_mean = iat_mean;
    *out_var = iat_var;

    // Must match AE.py fixed_preprocess(): clamp(raw, feature_max) / feature_max.
    // x[] is fixed-point normalized input in the range [0, SCALE_FACTOR].
    x[0] = normalize_feature(stats->read_count, feature_max[0]);
    x[1] = normalize_feature(stats->write_count, feature_max[1]);
    x[2] = normalize_feature(stats->open_count, feature_max[2]);
    x[3] = normalize_feature(stats->exec_count, feature_max[3]);
    x[4] = normalize_feature(stats->getdents_count, feature_max[4]);
    x[5] = normalize_feature(stats->socket_count, feature_max[5]);
    x[6] = normalize_feature(stats->connect_count, feature_max[6]);
    x[7] = normalize_feature(stats->mmap_count, feature_max[7]);
    x[8] = normalize_feature(stats->mprotect_count, feature_max[8]);
    x[9] = normalize_write_read_ratio(stats->write_count, stats->read_count);
    x[10] = normalize_feature(iat_mean, feature_max[10]);
    x[11] = normalize_feature(iat_var, feature_max[11]);

    // 1. Encoder Layer 0 (Linear + LeakyReLU slope 0.1)
    long long h1[6] = {0};
    #pragma unroll
    for (int i = 0; i < 6; i++) {
        long long sum = encoder_0_bias[i] * SCALE_FACTOR;
        #pragma unroll
        for (int j = 0; j < NUM_FEATURES; j++) {
            sum += (x[j] * encoder_0_weight[i][j]);
        }
        h1[i] = sum / SCALE_FACTOR;
        h1[i] = leaky_relu_fixed(h1[i]);
    }

    // 2. Encoder Layer 2 (Linear)
    long long h2[3] = {0};
    #pragma unroll
    for (int i = 0; i < 3; i++) {
        long long sum = encoder_2_bias[i] * SCALE_FACTOR;
        #pragma unroll
        for (int j = 0; j < 6; j++) {
            sum += (h1[j] * encoder_2_weight[i][j]);
        }
        h2[i] = sum / SCALE_FACTOR;
    }

    // 3. Decoder Layer 0 (Linear + LeakyReLU slope 0.1)
    long long h3[6] = {0};
    #pragma unroll
    for (int i = 0; i < 6; i++) {
        long long sum = decoder_0_bias[i] * SCALE_FACTOR;
        #pragma unroll
        for (int j = 0; j < 3; j++) {
            sum += (h2[j] * decoder_0_weight[i][j]);
        }
        h3[i] = sum / SCALE_FACTOR;
        h3[i] = leaky_relu_fixed(h3[i]);
    }

    // 4. Decoder Layer 2 (Linear)
    long long h4[NUM_FEATURES] = {0};
    #pragma unroll
    for (int i = 0; i < NUM_FEATURES; i++) {
        long long sum = decoder_2_bias[i] * SCALE_FACTOR;
        #pragma unroll
        for (int j = 0; j < 6; j++) {
            sum += (h3[j] * decoder_2_weight[i][j]);
        }
        h4[i] = sum / SCALE_FACTOR;
    }

    // 5. Compute sum of squared reconstruction error in fixed-point units.
    // AE_THRESHOLD is exported as ceil(float_loss * SCALE_FACTOR).
    long long error_sum = 0;
    #pragma unroll
    for (int i = 0; i < NUM_FEATURES; i++) {
        long long diff = x[i] - h4[i];
        error_sum += (diff * diff) / SCALE_FACTOR;
    }

    return (u32)error_sum;
}

// ---------------------------------------------------------
// TRACEPOINT LOGIC
// ---------------------------------------------------------
RAW_TRACEPOINT_PROBE(sys_enter) {
    u32 pid = bpf_get_current_pid_tgid() >> 32;
    u32 sys_id = ctx->args[1];
    u64 ts = bpf_ktime_get_ns();

    // Only process for specific syscalls (filter empty windows)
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

    if (stats->last_ts > 0 && ts > stats->last_ts) {
        u64 iat_ns = ts - stats->last_ts;
        u64 iat_us = iat_ns / 1000;
        if (iat_us > feature_max[10]) iat_us = feature_max[10];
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

    // Evaluate every 250 syscalls
    if (stats->tracked_count >= 250) {
        u64 mean = 0, var = 0;
        u32 recon_error = compute_reconstruction_error(stats, &mean, &var);
        
        struct cusp_event_t event = {};
        
        event.pid = pid;
        event.reconstruction_error = recon_error;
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
        event.iat_mean_us = mean;
        event.iat_variance = var;
        bpf_get_current_comm(&event.comm, sizeof(event.comm));

        if (recon_error > AE_THRESHOLD) {
            cusp_events.perf_submit(ctx, &event, sizeof(event));
        }

        // Reset metrics to avoid cumulative overflow and match training windows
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
        // Do NOT reset last_ts so we can calculate IAT for the next window
    }

    return 0;
}
