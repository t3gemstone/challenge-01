/*
  Sifir Atik Asistani - ESP32 / ESP8266 eyleyici (servo + LED)

  T3 Gemstone O1 karari verir (yapay zeka cikarimi tamamen kartta yapilir), bu kart yalnizca
  yerel Wi-Fi uzerinden gelen komutla servoyu dogru bolmeye cevirir. Internet gerekmez.

  Komutlar (HTTP GET):
    http://<esp-ip>/ac?bolme=plastik   -> servo plastik acisina doner, LED yanip soner
    http://<esp-ip>/ev                 -> servo orta konuma (90 derece)
    http://<esp-ip>/durum              -> son komut (JSON)

  Kurulum (Arduino IDE):
    - ESP32 icin: Kart yoneticisinden "esp32" (Espressif), Kutuphane yoneticisinden "ESP32Servo"
    - ESP8266 icin: Kart yoneticisinden "esp8266" (Servo kutuphanesi dahili)
    - Asagidaki WIFI_AG ve WIFI_SIFRE'yi doldurun. GERCEK SIFREYI GITHUB'A YUKLEMEYIN
      (sartname md. 8: repoda parola olmamali). Yuklemeden once tekrar "AG_ADINIZ" yapin.
    - Seri monitorde (115200) ESP'nin IP adresi yazar; canli.py'ye --esp http://<ip> olarak verin.

  Baglanti:
    Servo sinyal -> ESP32: GPIO13  |  ESP8266 (NodeMCU): D5 (GPIO14)
    Servo +5V    -> harici 5V (USB guc bankasi / 5V adaptor), GND'ler ortak
*/

#if defined(ESP8266)
  #include <ESP8266WiFi.h>
  #include <ESP8266WebServer.h>
  #include <Servo.h>
  ESP8266WebServer sunucu(80);
  const int SERVO_PIN = 14;   // D5
#else
  #include <WiFi.h>
  #include <WebServer.h>
  #include <ESP32Servo.h>
  WebServer sunucu(80);
  const int SERVO_PIN = 13;
#endif

#ifndef LED_BUILTIN
  #define LED_BUILTIN 2
#endif

const char* WIFI_AG    = "AG_ADINIZ";
const char* WIFI_SIFRE = "AG_SIFRENIZ";

Servo servo;
String sonBolme = "yok";

// canli.py'deki SERVO_ACILARI ile ayni tablo
int aciBul(const String& bolme) {
  if (bolme == "plastik") return 0;
  if (bolme == "cam")     return 36;
  if (bolme == "metal")   return 72;
  if (bolme == "kagit")   return 108;
  if (bolme == "organik") return 144;
  return 90;
}

void ledYak(int kez) {
  for (int i = 0; i < kez; i++) {
    digitalWrite(LED_BUILTIN, LOW);  delay(80);
    digitalWrite(LED_BUILTIN, HIGH); delay(80);
  }
}

void ac() {
  String bolme = sunucu.hasArg("bolme") ? sunucu.arg("bolme") : "";
  if (bolme.length() == 0) { sunucu.send(400, "text/plain", "bolme parametresi yok"); return; }
  int aci = aciBul(bolme);
  servo.write(aci);
  sonBolme = bolme;
  Serial.printf("Komut: %s -> %d derece\n", bolme.c_str(), aci);
  sunucu.send(200, "application/json", "{\"bolme\":\"" + bolme + "\",\"aci\":" + String(aci) + "}");
  ledYak(2);
}

void ev() {
  servo.write(90);
  sonBolme = "ev";
  sunucu.send(200, "application/json", "{\"aci\":90}");
}

void durum() {
  sunucu.send(200, "application/json", "{\"son\":\"" + sonBolme + "\"}");
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_BUILTIN, OUTPUT);
  digitalWrite(LED_BUILTIN, HIGH);
  servo.attach(SERVO_PIN, 500, 2500);   // 0.5-2.5 ms (canli.py KartServo ile ayni)
  servo.write(90);

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_AG, WIFI_SIFRE);
  Serial.print("Wi-Fi'ye baglaniyor");
  while (WiFi.status() != WL_CONNECTED) { delay(400); Serial.print("."); }
  Serial.println();
  Serial.print("Hazir. Adres: http://");
  Serial.println(WiFi.localIP());

  sunucu.on("/ac", ac);
  sunucu.on("/ev", ev);
  sunucu.on("/durum", durum);
  sunucu.begin();
  ledYak(3);
}

void loop() {
  sunucu.handleClient();
}
