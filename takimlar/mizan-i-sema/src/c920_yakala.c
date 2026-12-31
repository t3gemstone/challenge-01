/*
 * SHS-VisNav — Logitech C920 (USB UVC) libuvc yakalayici (uvcvideo.ko gerekmez).
 * Oto-odagi sonsuza kilitler ve son MJPEG kareyi atomik olarak /dev/shm/c920_latest.jpg yazar.
 * Derleme (T3-GEM-O1):
 *   gcc -O2 c920_yakala.c -luvc -o /usr/local/bin/c920_yakala
 */
#include <libuvc/libuvc.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static volatile sig_atomic_t g_stop = 0;
static const char *TMP_PATH = "/dev/shm/c920_tmp.jpg";
static const char *OUT_PATH = "/dev/shm/c920_latest.jpg";

static void on_sig(int s) { (void)s; g_stop = 1; }

static void cb(uvc_frame_t *frame, void *ptr) {
    (void)ptr;
    if (g_stop || !frame || frame->data_bytes < 1000) return;
    FILE *f = fopen(TMP_PATH, "wb");
    if (!f) return;
    fwrite(frame->data, 1, frame->data_bytes, f);
    fclose(f);
    rename(TMP_PATH, OUT_PATH);
}

int main(void) {
    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);

    uvc_context_t *ctx = NULL;
    uvc_device_t *dev = NULL;
    uvc_device_handle_t *devh = NULL;
    uvc_stream_ctrl_t ctrl;

    if (uvc_init(&ctx, NULL) < 0) { fprintf(stderr, "uvc_init hatasi\n"); return 1; }
    if (uvc_find_device(ctx, &dev, 0x046d, 0x08e5, NULL) < 0) {
        /* Herhangi bir UVC kamera dene */
        if (uvc_find_device(ctx, &dev, 0, 0, NULL) < 0) {
            fprintf(stderr, "UVC kamera bulunamadi\n");
            uvc_exit(ctx);
            return 2;
        }
    }
    if (uvc_open(dev, &devh) < 0) {
        fprintf(stderr, "uvc_open hatasi\n");
        uvc_unref_device(dev); uvc_exit(ctx); return 3;
    }

    uvc_set_focus_auto(devh, 0);
    uvc_set_focus_abs(devh, 0);

    if (uvc_get_stream_ctrl_format_size(devh, &ctrl, UVC_FRAME_FORMAT_MJPEG, 640, 480, 30) < 0) {
        fprintf(stderr, "MJPEG 640x480@30 acilamadi\n");
        uvc_close(devh); uvc_unref_device(dev); uvc_exit(ctx); return 4;
    }
    if (uvc_start_streaming(devh, &ctrl, cb, NULL, 0) < 0) {
        fprintf(stderr, "start_streaming hatasi\n");
        uvc_close(devh); uvc_unref_device(dev); uvc_exit(ctx); return 5;
    }

    printf("[C920] 640x480@30 MJPEG canli -> %s (odak sonsuza kilitli)\n", OUT_PATH);
    fflush(stdout);
    while (!g_stop) usleep(50000);

    uvc_stop_streaming(devh);
    uvc_close(devh);
    uvc_unref_device(dev);
    uvc_exit(ctx);
    return 0;
}
