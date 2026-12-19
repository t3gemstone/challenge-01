/*
 * SHS-VisNav — ICM-20948 (9-eksen IMU + AK09916 pusula) 100 Hz arka plan C koprusu.
 * Derleme (T3-GEM-O1):
 *   gcc -O2 -shared -fPIC imu_kopru.c ~/examples/imu/icm20948.c ~/examples/imu/ahrs.c \
 *       -I~/examples/imu -lm -lpthread -o /usr/local/lib/libshs_imu.so
 */
#include "icm20948.h"
#include "ahrs.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static icm20948_data_t g_data;
static icm20948_handle_t g_dev = NULL;
static ahrs_t g_ahrs;
static pthread_t g_thr;
static pthread_mutex_t g_mtx = PTHREAD_MUTEX_INITIALIZER;
static atomic_int g_running = 0;

static float g_roll = 0, g_pitch = 0, g_yaw = 0, g_heading = 0;
static float g_gx = 0, g_gy = 0, g_gz = 0;
static double g_t_mono = 0.0;

static double now_mono(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void *imu_loop(void *arg) {
    (void)arg;
    double prev = now_mono();
    while (atomic_load(&g_running)) {
        if (icm20948_get_agmt(g_dev) == 0) {
            double t = now_mono();
            float dt = (float)(t - prev);
            if (dt <= 0.0f || dt > 0.2f) dt = 0.01f;
            prev = t;

            float mx = g_data.mag_valid ? g_data.mx : 0.0f;
            float my = g_data.mag_valid ? g_data.my : 0.0f;
            float mz = g_data.mag_valid ? g_data.mz : 0.0f;
            ahrs_update(&g_ahrs, g_data.gx, g_data.gy, g_data.gz,
                        g_data.ax, g_data.ay, g_data.az, mx, my, mz, dt);

            float r = 0, p = 0, y = 0;
            ahrs_get_euler(&g_ahrs, &r, &p, &y);
            float hdg = ahrs_get_heading(&g_ahrs, 0.0f);

            pthread_mutex_lock(&g_mtx);
            g_roll = r; g_pitch = p; g_yaw = y; g_heading = hdg;
            g_gx = g_data.gx; g_gy = g_data.gy; g_gz = g_data.gz;
            g_t_mono = t;
            pthread_mutex_unlock(&g_mtx);
        }
        usleep(9500); /* ~100 Hz */
    }
    return NULL;
}

int shs_imu_baslat(const char *spi_dev) {
    if (atomic_load(&g_running)) return 0;
    memset(&g_data, 0, sizeof(g_data));
    g_dev = icm20948_create(&g_data, "shs_imu");
    if (!g_dev) return -1;
    if (icm20948_spi_bus_init(g_dev, spi_dev ? spi_dev : "/dev/spidev0.3") != 0) {
        icm20948_delete(g_dev); g_dev = NULL; return -2;
    }
    icm20948_config_t cfg;
    icm20948_config_default(&cfg);
    if (icm20948_configure(g_dev, &cfg) != 0) {
        icm20948_delete(g_dev); g_dev = NULL; return -3;
    }
    /* Kisa gyro kalibrasyonu (kart hareketliyse hata vermeden devam eder) */
    (void)icm20948_calibrate_gyro(g_dev, 50, 5000);
    ahrs_init(&g_ahrs, 1.0f, 0.01f);
    atomic_store(&g_running, 1);
    if (pthread_create(&g_thr, NULL, imu_loop, NULL) != 0) {
        atomic_store(&g_running, 0);
        icm20948_delete(g_dev); g_dev = NULL; return -4;
    }
    return 0;
}

int shs_imu_oku(float *out7, double *t_mono) {
    if (!atomic_load(&g_running)) return -1;
    pthread_mutex_lock(&g_mtx);
    out7[0] = g_roll;
    out7[1] = g_pitch;
    out7[2] = g_yaw;
    out7[3] = g_heading;
    out7[4] = g_gx;
    out7[5] = g_gy;
    out7[6] = g_gz;
    if (t_mono) *t_mono = g_t_mono;
    pthread_mutex_unlock(&g_mtx);
    return 0;
}

void shs_imu_kapat(void) {
    if (!atomic_load(&g_running)) return;
    atomic_store(&g_running, 0);
    pthread_join(g_thr, NULL);
    if (g_dev) {
        icm20948_delete(g_dev);
        g_dev = NULL;
    }
}
