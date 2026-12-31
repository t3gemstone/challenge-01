# TIDL (C7x hızlandırıcı) — ÇALIŞIYOR (13 Aralık 2026, kart o1-07)

## Sonuç
- Çekirdekleri açan çözüm: `sudo apt update && sudo apt install -y t3-gem-o1-edgeai t3-edgeai-firmware` + reboot (postinst, `uEnv.txt`
  overlays satırına `k3-am67a-t3-gem-o1-edgeai-apps.dtbo` ekler). Lab kartında bu paketler önceden kurulu değildi.
- Derleme: x86 Linux, `tidl_tools` **11_00_06_00** (T3 topluluğunda aynı hata için önerilen etiket; 11_00_08_00 ile derlenen model
  kartın `libtidl_onnxrt_EP` 11_00_12_00 sürümüyle uyuşmayıp "Create state function failed" verdi). Model girdisine
  `onnx.shape_inference.infer_shapes` uygulamak şart (aksi halde tüm katmanlar "Unknown input dimension" ile reddedilir).
  Derleme: 8 bit, 24 kalibrasyon yaması. 56/56 düğüm C7x'e gitti.
- Gövde, tek yama: CPU 35,2 ms → C7x 2,3 ms; embedding kosinüs benzerliği ort. 0,95, min 0,885 (INT8).
- 141 klip, tüm hat: CPU AUC 0,9949, ort. 349 ms, p95 946 ms; TIDL AUC 0,9955, ort. 118 ms, p95 215 ms (model_int8: 0,9955 / 119 ms).
- Kullanım ve komutlar: `KART_ADIMLARI.txt` (EK v10), kod: `src/yamnet_govde.py` (`GovdeGomucu(tidl_artifacts=...)`), `src/emb_skor.py` (`SES_TIDL=1`).
- Not: Python'da TIDL için sistem onnxruntime 1.15 (`/usr/local/lib/python3.10/dist-packages`) kullanılmalı; kullanıcı-site onnxruntime 1.23'te TIDL yok.

## Eski plan notları (tarihsel)

## Durum (13 Aralık 2026)
- Kartta C7x ve R5F çekirdekleri açılışta başlamıyor: `remoteproc: bad phdr ... Failed to load program segments: -22`.
  Firmware dosyaları `/lib/firmware` içinde var; açılış `overlays=` listesinde `k3-am67a-t3-gem-o1-edgeai-apps.dtbo` yok
  (dosya `/boot/overlays` içinde mevcut). Bellek bölgelerini bu overlay'in tanımladığı düşünülüyor (doğrulanmadı). Overlay'i
  eklemek/reboot T3 desteğinin ya da kaptanın yetkisinde.
- Kartta kurulu: `arm-tidl-j722s` 11.0.0-2 (`libtidl_onnxrt_EP.so`, `libtidl_tfl_delegate.so`), `t3-onnxruntime` 1.15.0-3
  (yalnızca C/C++ başlık + kütüphane; Python bağlayıcısı yok). apt'te `edgeai-dl-inferer`, `edgeai-tiovx-modules` 11.0.0 hazır.
  `onnxruntime-tidl` pip'te yok.

## Bizim tarafta hazır olanlar
- `model/emb/yamnet_govde_tidl.onnx`: YAMNet'in CNN gövdesi. Girdi `[1,1,96,64]` (log-mel yaması), çıktı `[1,1024]`
  embedding; yalnızca Conv(27) + Relu + GlobalAveragePool + Squeeze, sabit şekil. Tam YAMNet ONNX'iyle embedding farkı 0.
- `src/yamnet_govde.py`: log-mel'i numpy ile hesaplar (YAMNet'inkiyle fark ≤ 4e-5) ve gövdeyi yama yama çalıştırır.
  Tam modelle embedding farkı ≤ 7e-5, CPU'da hız aynı. `GovdeGomucu.oturum`, TIDL ile derlenmiş oturumla değiştirilebilir.
- Önişleme (log-mel) CPU'da kalır, yalnızca CNN gövdesi hızlandırıcıya gider. Otoenkoder zaten çok hafif (CPU).

## Kalan adımlar (sırayla)
1. **Overlay/çekirdekler:** T3 desteğine ya da kaptana sor: edgeai-apps overlay'i eklenip reboot edilebilir mi; jüri kartında hazır mı.
2. **Derleme (x86 Linux, SDK sürümüyle aynı):** Model derlemesi x86 bilgisayarda yapılır. `edgeai-tidl-tools` deposunu kartın
   TIDL sürümüne (11.0) uygun etiketle klonla, `setup.sh` ile `tidl_tools`'u kur, `model_configs.py`'ye gövde modelini ekleyip
   `onnxrt_ep.py -c` ile derle (INT8 kalibrasyonu için 20-30 log-mel yaması: `src/yamnet_govde.log_mel` ile üretilir).
   Not: Bu çalışma ortamında `software-dl.ti.com` erişilemediği için derleme burada yapılamadı.
3. **Artifact'ları karta kopyala** ve kartta çalıştır. Python için TIDL sağlayıcılı onnxruntime gerekir; kartta yalnızca C++
   sürümü var. Seçenekler: T3'ten Python örneği/wheel istemek, ya da küçük bir C++ çalıştırıcı yazmak.
4. **Doğrula:** AUC ve süre CPU sonuçlarıyla karşılaştırılır; sonuç README'ye yazılır.

## Dürüst riskler
- Bu adımlar kartta henüz denenmedi. INT8 derlemesi embedding'i bir miktar değiştirir; birleşik model yeniden eğitilmeli.
- Python TIDL bağlayıcısı olmazsa C++ gerekir ve zaman alır. Önce adım 1'in cevabı gerekli.
