"""Çalışan GemMetric HDMI sürecini durdurmadan kaynak kullanımını örnekle."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time


def service():
    values = subprocess.check_output(
        ["systemctl", "show", "gemmetric-hdmi.service", "-p", "MainPID",
         "-p", "NRestarts", "-p", "InvocationID"], text=True)
    fields = dict(line.split("=", 1) for line in values.splitlines())
    if int(fields["MainPID"]) <= 0:
        raise SystemExit("HDMI servisi çalışmıyor.")
    return fields


def temperatures():
    result = {}
    for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            label = (zone / "type").read_text().strip()
            result[f"{zone.name}/{label}"] = int((zone / "temp").read_text()) / 1000
        except (OSError, ValueError):
            continue
    return result


def sample(pid):
    directory = Path("/proc") / str(pid)
    # Komut adında boşluk olabilir. Sağ parantezden sonra alan 3 başlar.
    fields = (directory / "stat").read_text().rsplit(")", 1)[1].split()
    cpu = (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    rss = int(fields[21]) * os.sysconf("SC_PAGE_SIZE") / 2**20
    return time.monotonic(), cpu, rss, temperatures()


def measure(seconds, interval, state=service):
    before = state()
    pid = before["MainPID"]
    start, cpu0, memory, heat = sample(pid)
    peak = memory
    previous = start
    index = 0
    while previous - start < seconds:
        time.sleep(min(interval, seconds - (previous - start)))
        now, cpu, rss, temps = sample(pid)
        peak = max(peak, rss)
        for name, value in temps.items():
            heat[name] = max(heat.get(name, value), value)
        previous = now
        index += 1
    if state() != before:
        raise SystemExit("Servis değişti veya yeniden başladı. Ölçüm geçersiz.")
    return dict(sure_sn=round(now-start, 2), ornek_sayisi=index+1,
                cpu_ortalama_yuzde=round(100*(cpu-cpu0)/(now-start), 2),
                rss_en_yuksek_mib=round(peak, 2), sicaklik_en_yuksek_c=heat,
                yeniden_baslatma_artisi=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sure", type=int, default=60, help="Ölçüm süresi (saniye)")
    parser.add_argument("--aralik", type=int, default=1, help="Örnek aralığı (saniye)")
    args = parser.parse_args()
    if min(args.sure, args.aralik) < 1:
        parser.error("Süre ve aralık en az 1 saniye olmalı.")
    try:
        print(json.dumps(measure(args.sure, args.aralik), ensure_ascii=False, indent=2))
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Servis veya süreç bilgisi okunamadı. {exc}") from exc
