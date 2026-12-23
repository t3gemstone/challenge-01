import csv
import sys

def anomali_tespit_et(sicaklik, titresim):
    # Esik degerleri: Sicaklik > 75.0 C veya Titresim > 4.5 mm/s ise anomali
    if sicaklik > 75.0 or titresim > 4.5:
        return 1  # Anomali / Ariza Riski
    return 0  # Normal Calisma

def main():
    dosya_yolu = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "takimlar/AnkaraEdgeAI/test-seti/sensor_verileri.csv"
    )

    toplam_kayit = 0
    anomali_sayisi = 0

    try:
        with open(dosya_yolu, mode="r", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            for row in reader:
                toplam_kayit += 1
                sicaklik = float(row["sicaklik"])
                titresim = float(row["titresim"])
                durum = anomali_tespit_et(sicaklik, titresim)

                if durum == 1:
                    anomali_sayisi += 1
                    print(
                        f"[UYARI] Zaman: {row['zaman']} | Sicaklik: {sicaklik}C | Titresim: {titresim} -> ANOMALI TESPIT EDILDI"
                    )

        print("-" * 50)
        print(f"Analiz Tamamlandi. Toplam Veri: {toplam_kayit}")
        print(f"Tespit Edilen Anomali Sayisi: {anomali_sayisi}")
        print(f"Normal Calisma Sayisi: {toplam_kayit - anomali_sayisi}")

    except FileNotFoundError:
        print(f"Hata: {dosya_yolu} bulunamadi.")
        sys.exit(1)

if __name__ == "__main__":
    main()
